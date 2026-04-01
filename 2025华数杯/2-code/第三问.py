# -*- coding: utf-8 -*-
"""
Created on Sat Aug  9 12:51:48 2025

@author: ASUS
"""


from scipy.optimize import curve_fit
from scipy import stats
from math import sqrt, pi, exp
from scipy.integrate import solve_ivp
import numpy as np
import pandas as pd
from lmfit import minimize, Parameters, report_fit

# 物理常数
R = 8.314
kB = 1.38e-23

# 物料属性参数
ms0 = 6e-3
rho_s = 1.26e3  # kg/m3

mDMF = 24e-3
rho_DMF = 0.944e3
rho_c = 1.30e3
#%%

# 蒸发阶段
def _vvap_(k1, kh, T, H, SC, mDMF_t, ms_out, mc_out):
    mc0 = SC * 0.01 * 3e-2
    Vc = (mc0 - mc_out) / rho_c
    Vs = ms0 / rho_s
    VDMF = mDMF_t / rho_DMF
    V_sol = Vc + Vs + VDMF
    P_sat = 10 ** (6.934 - 1234.731 / (T + 216.888))  # Antoine方程
    return k1 * (VDMF / V_sol) * P_sat * (1 - kh * 0.01 * H)


# 析出过程
def Ss(T, a1, b1, c1):
    return a1 * T ** 2 + b1 * T + c1

def Sc(T, a2, b2, c2):
    return a2 * T ** 2 + b2 * T + c2

def mc_out(mDMF_t, T, SC, a2, b2, c2):
    mc0 = SC * 0.01 * 3e-2
    mc__out = max(0, mc0 - mDMF_t * Sc(T, a2, b2, c2))  # 析出量
    return mc__out

def ms_out(mDMF_t, T, a1, b1, c1):
    ms__out = max(0, ms0 - mDMF_t * Ss(T, a1, b1, c1))  # 析出量
    return ms__out

#%%
# 成孔过程
def r0(ms_out_val, N0):
    if N0 <= 0 or ms_out_val <= 0:
        return 0
    return ((3 * ms_out_val) / (4 * pi * rho_s * N0)) ** (1/3)

def _D_(T, SC, mc_out_val, ms_out_val, mDMF_t, nita, E_nita, N0):
    nita_T = nita * exp(E_nita / (R * T))
    mc0 = SC * 0.01 * 3e-2
    Vc = (mc0 - mc_out_val) / rho_c
    Vs = ms0 / rho_s
    VDMF = mDMF_t / rho_DMF
    V_sol = Vc + Vs + VDMF
    fai_c = (mc_out_val / rho_c) / V_sol if V_sol != 0 else 0
    # 修正：将nita_T(...)改为nita_T*(...)
    return (kB * T) / (6 * pi * nita_T * (1 + 2.5 * fai_c) * r0(ms_out_val, N0))

def v_average(kv, T, SC, mc_out_val, ms_out_val, mDMF_t, nita, E_nita, N0):
    D = _D_(T, SC, mc_out_val, ms_out_val, mDMF_t, nita, E_nita, N0)
    return kv * sqrt(max(D, 0))  # 确保根号内非负

def collision(t, kv, kz, kn, T, SC, mc_out_val, ms_out_val, mDMF_t, nita, E_nita, N0):
    mc0 = SC * 0.01 * 3e-2
    Vc = (mc0 - mc_out_val) / rho_c
    Vs = ms0 / rho_s
    VDMF = mDMF_t / rho_DMF
    V_sol = Vc + Vs + VDMF
    
    r0_val = r0(ms_out_val, N0)
    if V_sol == 0 or r0_val == 0:
        return 0
        
    n = (ms_out_val / (rho_s * (4/3) * pi * r0_val ** 3 * V_sol)) * exp(-kn * t)
    Z = sqrt(2) * n * pi * r0_val ** 2 * v_average(kv, T, SC, mc_out_val, ms_out_val, mDMF_t, nita, E_nita, N0)
    return kz * Z * (4/3) * pi * r0_val ** 3 * rho_s

def absorb(k_grow, kv, T, SC, mc_out_val, ms_out_val, mDMF_t, nita, E_nita, N0):
    mc0 = SC * 0.01 * 3e-2
    Vc = (mc0 - mc_out_val) / rho_c
    Vs = ms0 / rho_s
    VDMF = mDMF_t / rho_DMF
    V_sol = Vc + Vs + VDMF
    
    if V_sol == 0:
        return 0
        
    return k_grow * v_average(kv, T, SC, mc_out_val, ms_out_val, mDMF_t, nita, E_nita, N0) * (ms_out_val / V_sol)
#%%%
best_params=()                                     ################################################################################################################
# 主程序
def model(x):
    # 解析参数
    T=x[0]*(50-30+273.15)+30
    H=x[1]*40+50
    SC=x[2]*4+6
    k1, kh, N0, kz, kv, k_grow, kp, kn, a1, b1, c1, a2, b2, c2, nita, E_nita = best_params
    mc0 = SC * 0.01 * 3e-2
    
    def system_of_equations(t, y):
        dydt = np.zeros_like(y)
        # y0: mDMF_t, y1: ms_out, y2: mc_out, y3: MCOLLISION, y4: Mabsorb
        dydt[0] = -_vvap_(k1, kh, T, H, SC, y[0], y[1], y[2])
        dydt[1] = max(0, ms0 - y[0] * Ss(T, a1, b1, c1) - y[3] - y[4])
        dydt[2] = max(0, mc0 - y[0] * Sc(T, a2, b2, c2))
        dydt[3] = collision(t, kv, kz, kn, T, SC, y[2], y[1], y[0], nita, E_nita, N0)
        dydt[4] = absorb(k_grow, kv, T, SC, y[2], y[1], y[0], nita, E_nita, N0) * (y[3] + y[4])
        return dydt
    
    # 定义终止事件：当dydt[0] < 1e-12时触发
    def termination_event(t, y):
        current_dydt0 = _vvap_(k1, kh, T, H, SC, y[0], y[1], y[2])
        return current_dydt0 - 1e-5  # 当条件满足时返回0                                         ##################################
    
    # 修正拼写错误：terminanl -> terminal
    termination_event.terminal = True
    termination_event.direction = -1  # 只检测从上方穿过阈值
    
    y0 = [24e-3, 0, 0, 0, 0]
    # 修正t_span格式：solve_ivp的t_span只需要开始和结束，不需要步长
    t_span = (0, 36000) ############################################################################################
    sol = solve_ivp(
        system_of_equations, 
        t_span, 
        y0, 
        method='RK45',
        rtol=1e-6, 
        atol=1e-9, 
        events=termination_event
    )
    
    # 检查求解是否成功
    if not sol.success:
        print(f"求解失败: {sol.message}")
        return np.nan
        
    # 计算最终孔面积占比
    M = kp * (sol.y[3, -1] + sol.y[4, -1])
    return M
#%%遗传算法
'''
import matplotlib.pyplot as plt
import numpy as np
from math import cos, sin, pi, acos, atan, sqrt
import seaborn as sns
sns.set()
# Constants and parameters
POP_SIZE = 200
NUM_PARAMS = 3
NUM_GENERATIONS = 100
MUTATION_RATE = 0.1
CROSSOVER_PROB = 0.8

# Initialize population
def initialize_population(pop_size, num_params):
    return np.random.rand(pop_size, num_params)



# Fitness function (RMSE)
def fitness(T,H,SC,best_params):
    
    return model(T, H, SC, best_params)

# Tournament selection
def tournament_selection(population, fitness_scores, tournament_size=3):
    selected_parents = []
    pop_size = len(population)
    
    for _ in range(pop_size):
        tournament_indices = np.random.choice(pop_size, size=tournament_size, replace=False)
        tournament_fitness = fitness_scores[tournament_indices]
        selected_parents.append(population[tournament_indices[np.argmin(tournament_fitness)]])
        
    return np.array(selected_parents)

# Single-point crossover
def crossover(parents, crossover_prob=CROSSOVER_PROB):
    if np.random.rand() < crossover_prob:
        crossover_point = np.random.randint(1, len(parents[0]))
        child1 = np.concatenate([parents[0][:crossover_point], parents[1][crossover_point:]])
        child2 = np.concatenate([parents[1][:crossover_point], parents[0][crossover_point:]])
    else:
        child1, child2 = parents[0].copy(), parents[1].copy()
    
    return child1, child2

# Mutation
def mutate(child, mutation_rate=MUTATION_RATE):
    for i in range(len(child)):
        if np.random.rand() < mutation_rate:
            child[i] = np.random.rand()
    return child

# Genetic algorithm
def genetic_algorithm(num_generations, pop_size, num_params):
    population = initialize_population(pop_size, num_params)
    best_fitness_history = []
    
    for generation in range(num_generations):
        fitness_scores = np.array([fitness(x) for x in population])
        best_fitness = np.min(fitness_scores)
        best_individual = population[np.argmin(fitness_scores)]
        best_fitness_history.append(best_fitness)
        
        next_population = [best_individual]  # 精英主义Elitism: preserve the best individual
        
        while len(next_population) < pop_size:
            parents = tournament_selection(population, fitness_scores)
            child1, child2 = crossover(parents)
            child1 = mutate(child1)
            child2 = mutate(child2)
            next_population.extend([child1, child2])
        
        population = np.array(next_population[:pop_size])
    
    # Final best individual and fitness
    final_fitness_scores = np.array([fitness(x) for x in population])
    best_individual = population[np.argmin(final_fitness_scores)]
    best_fitness = np.min(final_fitness_scores)
    
    
    # 创建图像
    plt.figure(figsize=(8, 6))
    
    # 使用Seaborn的线性回归图绘制数据
    sns.lineplot(x=range(1, len(best_fitness_history) + 1), y=best_fitness_history, marker='o', color='b')
    
    # 设置标签和标题
    plt.xlabel('Generation')
    plt.ylabel('Fitness')
    plt.title('Fitness Change in Genetic Algorithm')
    
    # 显示网格
    plt.grid(True)
    
    # 调整布局
    plt.tight_layout()
    
    # 显示图像
    plt.show()

    return best_individual, best_fitness, best_fitness_history
    return best_individual, best_fitness, best_fitness_history

# Run the genetic algorithm
best_individual, best_fitness, best_fitness_history = genetic_algorithm(NUM_GENERATIONS, POP_SIZE, NUM_PARAMS)
print("最优调控参数:", best_individual)
print("最小欧氏距离:", best_fitness)

'''
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from multiprocessing import Pool
import time
from scipy.spatial.distance import pdist

# 配置中文字体
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
sns.set_style("whitegrid")

class FloatPointGA:
    def __init__(self, objective_func, dim, bounds,
                 pop_size=100, max_generations=100,
                 early_stop=25, verbose=True):
        """
        浮点数遗传算法初始化（专为连续空间优化设计）
        :param objective_func: 目标函数（求最大值）
        :param dim: 参数维度
        :param bounds: 参数边界，格式为[(min1, max1), ..., (mindim, maxdim)]
        :param pop_size: 种群规模（建议为偶数）
        :param max_generations: 最大进化代数
        :param early_stop: 早停代数
        :param verbose: 是否打印过程信息
        """
        self.objective_func = objective_func
        self.dim = dim
        self.bounds = np.array(bounds, dtype=np.float64)
        self.pop_size = pop_size if pop_size % 2 == 0 else pop_size + 1
        self.max_generations = max_generations
        self.early_stop = early_stop
        self.verbose = verbose
        
        # 浮点数专用算子参数（自适应调整）
        self.sbx_eta = 20  # 模拟二进制交叉参数（值越大子代越接近父母）
        self.poly_mutation_eta = 20  # 多项式变异参数
        self.base_crossover_prob = 0.9  # 基础交叉概率
        self.base_mutation_prob = 0.1  # 基础变异概率
        self.elite_ratio = 0.05  # 精英保留比例
        
        # 种群与历史记录
        self.population = self._initialize_population()  # 直接初始化浮点数种群
        self.fitness = np.zeros(self.pop_size, dtype=np.float64)
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.diversity_history = []
        self.best_solution = np.zeros(dim, dtype=np.float64)
        self.best_fitness = -np.inf
        self.best_ever_solution = None
        self.best_ever_fitness = -np.inf
        
    def _initialize_population(self):
        """浮点数专用初始化：改进的拉丁超立方抽样，确保参数空间均匀覆盖"""
        population = np.zeros((self.pop_size, self.dim), dtype=np.float64)
        for i in range(self.dim):
            # 分层抽样避免初始种群聚集
            min_val, max_val = self.bounds[i]
            step = (max_val - min_val) / self.pop_size
            for j in range(self.pop_size):
                # 在每个子区间内随机采样
                population[j, i] = np.random.uniform(
                    min_val + j * step,
                    min_val + (j + 1) * step
                )
        return population
    
    def _evaluate_fitness(self):
        """并行评估适应度，直接处理浮点数"""
        with Pool() as pool:
            self.fitness = np.array(pool.map(self.objective_func, self.population), dtype=np.float64)
        return self.fitness
    
    def _select_parents(self):
        """浮点数优化选择：基于适应度的锦标赛选择，减轻选择压力波动"""
        parents = []
        # 按适应度排序，提高选择效率
        sorted_indices = np.argsort(-self.fitness)
        sorted_pop = self.population[sorted_indices]
        
        for _ in range(self.pop_size):
            # 锦标赛规模自适应调整（种群多样性低时扩大规模）
            diversity = self._calculate_diversity()
            tournament_size = max(2, min(5, int(3 + 2 * (1 - diversity / np.mean(self.bounds[:,1]-self.bounds[:,0])))))
            
            # 随机选择候选者
            candidates = np.random.choice(self.pop_size, tournament_size, replace=False)
            # 选择适应度最高的候选者
            winner_idx = candidates[np.argmax(self.fitness[candidates])]
            parents.append(self.population[winner_idx])
        
        return np.array(parents, dtype=np.float64)
    
    def _simulated_binary_crossover(self, parent1, parent2, generation):
        """
        浮点数专用交叉算子：模拟二进制交叉（SBX）
        特点：子代与父母在浮点数空间连续分布，适合高精度优化
        """
        # 交叉概率随进化阶段自适应调整
        progress = generation / self.max_generations
        crossover_prob = self.base_crossover_prob * (1 - 0.2 * progress)  # 后期略降
        
        if np.random.rand() < crossover_prob:
            child1 = np.empty_like(parent1)
            child2 = np.empty_like(parent2)
            
            for i in range(self.dim):
                x1, x2 = parent1[i], parent2[i]
                if x1 != x2:
                    if x1 > x2:
                        x1, x2 = x2, x1  # 确保x1 < x2
                    
                    # 计算SBX交叉参数
                    u = np.random.rand()
                    if u <= 0.5:
                        beta = (2 * u) ** (1 / (self.sbx_eta + 1))
                    else:
                        beta = (1 / (2 * (1 - u))) ** (1 / (self.sbx_eta + 1))
                    
                    # 生成子代浮点数
                    child1[i] = 0.5 * ((1 + beta) * x1 + (1 - beta) * x2)
                    child2[i] = 0.5 * ((1 - beta) * x1 + (1 + beta) * x2)
                else:
                    # 父母相同则直接复制
                    child1[i] = x1
                    child2[i] = x2
            
            # 边界检查（确保在参数范围内）
            for i in range(self.dim):
                child1[i] = np.clip(child1[i], self.bounds[i, 0], self.bounds[i, 1])
                child2[i] = np.clip(child2[i], self.bounds[i, 0], self.bounds[i, 1])
            
            return child1, child2
        else:
            return parent1.copy(), parent2.copy()
    
    def _polynomial_mutation(self, individual, generation):
        """
        浮点数专用变异算子：多项式变异
        特点：变异步长连续可调，适合精细优化
        """
        # 变异概率随进化阶段和个体质量自适应调整
        progress = generation / self.max_generations
        # 找到当前个体的适应度排名（1为最优）
        rank = np.argsort(-self.fitness)[np.argwhere(np.all(self.population == individual, axis=1)).flatten()[0]] + 1
        # 适应度差的个体（排名高）变异概率提高
        mutation_prob = self.base_mutation_prob * (1 + 0.5 * (rank / self.pop_size)) * (1 + progress)
        
        for i in range(self.dim):
            if np.random.rand() < mutation_prob:
                x = individual[i]
                x_min, x_max = self.bounds[i]
                # 计算多项式变异参数
                delta1 = (x - x_min) / (x_max - x_min)
                delta2 = (x_max - x) / (x_max - x_min)
                
                r = np.random.rand()
                if r <= 0.5:
                    # 左变异
                    mut_pow = 1 / (self.poly_mutation_eta + 1)
                    delta = (2 * r + (1 - 2 * r) * (1 - delta1) ** (self.poly_mutation_eta + 1)) ** mut_pow - 1
                else:
                    # 右变异
                    mut_pow = 1 / (self.poly_mutation_eta + 1)
                    delta = 1 - (2 * (1 - r) + 2 * (r - 0.5) * (1 - delta2) ** (self.poly_mutation_eta + 1)) ** mut_pow
                
                # 计算新值（确保在边界内）
                x_new = x + delta * (x_max - x_min)
                individual[i] = np.clip(x_new, x_min, x_max)
        
        return individual
    
    def _calculate_diversity(self):
        """浮点数种群多样性度量：平均欧氏距离"""
        if self.pop_size < 2:
            return 0.0
        # 计算所有个体间的平均距离
        distances = pdist(self.population, metric='euclidean')
        return np.mean(distances) if len(distances) > 0 else 0.0
    
    def _maintain_diversity(self, generation):
        """浮点数种群多样性维护策略"""
        diversity = self._calculate_diversity()
        self.diversity_history.append(diversity)
        
        # 动态多样性阈值（基于参数范围）
        param_range = np.mean(self.bounds[:, 1] - self.bounds[:, 0])
        min_diversity = 0.05 * param_range * (1 - generation / self.max_generations)
        
        if diversity < min_diversity:
            # 当多样性过低时，对5%的最差个体进行剧烈变异
            worst_indices = np.argsort(self.fitness)[:int(self.pop_size * 0.05)]
            for idx in worst_indices:
                # 随机重置为边界内的新值（比轻微变异更能恢复多样性）
                for i in range(self.dim):
                    self.population[idx, i] = np.random.uniform(self.bounds[i, 0], self.bounds[i, 1])
        
        return diversity
    
    def run(self):
        """运行浮点数遗传算法主流程"""
        start_time = time.time()
        no_improve_count = 0
        
        for generation in range(self.max_generations):
            # 评估适应度
            self._evaluate_fitness()
            current_best_idx = np.argmax(self.fitness)
            current_best_fitness = self.fitness[current_best_idx]
            current_best = self.population[current_best_idx].copy()
            
            # 更新历史最优
            if current_best_fitness > self.best_ever_fitness:
                self.best_ever_fitness = current_best_fitness
                self.best_ever_solution = current_best.copy()
                no_improve_count = 0
            else:
                no_improve_count += 1
                if no_improve_count >= self.early_stop:
                    if self.verbose:
                        print(f"早停触发：第{generation+1}代，连续{self.early_stop}代无改进")
                    break
            
            # 记录历史数据
            self.best_fitness_history.append(current_best_fitness)
            self.avg_fitness_history.append(np.mean(self.fitness))
            
            # 维护种群多样性
            diversity = self._maintain_diversity(generation)
            
            # 打印进度
            if self.verbose and (generation + 1) % 10 == 0:
                print(f"第{generation+1}代 | 最优适应度: {current_best_fitness:.8f} | "
                      f"平均适应度: {self.avg_fitness_history[-1]:.8f} | 多样性: {diversity:.6f}")
            
            # 选择父母
            parents = self._select_parents()
            
            # 生成下一代
            next_population = []
            
            # 精英保留（直接保留浮点数精英，无需解码）
            num_elite = max(1, int(self.elite_ratio * self.pop_size))
            elite_indices = np.argsort(-self.fitness)[:num_elite]
            next_population.extend(self.population[elite_indices].copy())
            
            # 交叉和变异生成后代
            while len(next_population) < self.pop_size:
                # 随机选择父母对
                p1_idx, p2_idx = np.random.choice(len(parents), 2, replace=False)
                # 浮点数专用交叉
                child1, child2 = self._simulated_binary_crossover(
                    parents[p1_idx], parents[p2_idx], generation
                )
                # 浮点数专用变异
                child1 = self._polynomial_mutation(child1, generation)
                child2 = self._polynomial_mutation(child2, generation)
                # 添加到下一代
                next_population.append(child1)
                if len(next_population) < self.pop_size:
                    next_population.append(child2)
            
            # 更新种群
            self.population = np.array(next_population[:self.pop_size], dtype=np.float64)
        
        # 计算总耗时
        elapsed_time = time.time() - start_time
        if self.verbose:
            print(f"算法完成，耗时: {elapsed_time:.2f}秒")
            print(f"全局最优适应度: {self.best_ever_fitness:.8f}")
        
        # 可视化结果
        self._plot_results()
        
        return self.best_ever_solution, self.best_ever_fitness
    
    def _plot_results(self):
        """绘制优化过程可视化"""
        plt.figure(figsize=(12, 8))
        
        # 适应度曲线
        plt.subplot(2, 1, 1)
        plt.plot(range(1, len(self.best_fitness_history)+1), self.best_fitness_history,
                 'b-', linewidth=2, label='最优适应度')
        plt.plot(range(1, len(self.avg_fitness_history)+1), self.avg_fitness_history,
                 'r--', linewidth=1.5, label='平均适应度')
        plt.xlabel('进化代数')
        plt.ylabel('适应度值（越大越好）')
        plt.title('浮点数遗传算法优化曲线')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 多样性曲线
        plt.subplot(2, 1, 2)
        if self.diversity_history:
            plt.plot(range(1, len(self.diversity_history)+1), self.diversity_history,
                     'g-', linewidth=2, label='种群多样性')
            plt.xlabel('进化代数')
            plt.ylabel('平均欧氏距离')
            plt.title('种群多样性变化')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
def end_(x):
    T=x[0]*(50-30+273.15)+30
    H=x[1]*40+50
    SC=x[2]*4+6
    return 41.33416666666666 + 13.311238166223786 * T  -2.3206031391106667 * H + 2.374920279986421 * SC -0.17685575485557958 * T**2 + 0.023899800699975896 * T*H  -0.1678868958886094 * T*SC + 0.016351339063882843 * H**2 -0.12788789238876305 * H*SC + 0.797495017499515 * SC**2

# --------------------------

# --------------------------
if __name__ == "__main__":
    
    
    
    
    dim= 3
    bounds = [(0,1)] * dim  
    
    # 初始化并运行浮点数遗传算法
    ga = FloatPointGA(
        objective_func=end_,
        dim=dim,
        bounds=bounds,
        pop_size=100,
        max_generations=150,
        early_stop=20,
        verbose=True
    )
    
    best_solution, best_fitness = ga.run()
    
    # 输出结果（注意：测试函数返回负值，实际最大值为0）
    print(f"最优解: {best_solution.round(6)}")
    print(f"最优函数值: {-best_fitness:.8f}（理论最大值为0）")




















