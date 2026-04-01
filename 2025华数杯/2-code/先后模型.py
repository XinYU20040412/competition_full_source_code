# -*- coding: utf-8 -*-
"""
Created on Sat Aug  9 11:32:34 2025

@author: ASUS
"""

from scipy.optimize import curve_fit
from scipy import stats
from math import sqrt, pi, exp
from scipy.integrate import solve_ivp
import numpy as np
import pandas as pd
from lmfit import minimize, Parameters, report_fit

# 物理常数与物料属性参数集中定义
PHYS_CONST = {
    'R': 8.314,
    'kB': 1.38e-23,
    'ms0': 6e-3,
    'rho_s': 1.26e3,  # kg/m3
    'mDMF': 24e-3,
    'rho_DMF': 0.944e3,
    'rho_c': 1.30e3,
    'term_threshold': 1e-5,  # 终止条件阈值
    't_max1': 36000,# 最大积分时间
    't_max2': 3600,
    'rtol': 1e-5,            # 相对容差
    'atol': 1e-8             # 绝对容差
}

class PhysicalModel:
    """物理模型封装类，减少重复计算并优化参数管理"""
    
    def __init__(self, T, H, SC, params):
        # 初始化参数，一次计算多次使用
        self.T = T
        self.H = H
        self.SC = SC
        self.params = params
        self.mc0 = SC * 0.01 * 3e-2  # 预计算常数
        
        # 解析参数并存储为实例变量，减少属性查找开销
        (self.k1, self.kh, self.N0, self.kz, self.kv, self.k_grow, 
         self.kp, self.kn, self.a1, self.b1, self.c1, self.a2, 
         self.b2, self.c2, self.nita, self.E_nita) = params
        
        
        
    def _calc_volumes(self, mDMF_t, mc_out_val,ms_out):
        """计算体积相关参数，避免重复计算"""
        VDMF = mDMF_t / PHYS_CONST['rho_DMF']
        V_S = (PHYS_CONST['ms0'] - ms_out) / PHYS_CONST['rho_s']  # 剩余环丁砜体积
        Vc = (self.mc0 - mc_out_val) / PHYS_CONST['rho_c']
        V_sol = Vc + V_S + VDMF
        return Vc, VDMF, V_sol
    
    # 蒸发阶段
    def _vvap_(self, mDMF_t, ms_out, mc_out):
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out,ms_out)
        if V_sol == 0:
            return 0.0
        # Antoine方程
        P_sat = 10 ** (6.934 - 1234.731 / (self.T + 216.888))
        return self.k1 * (VDMF / V_sol) * P_sat * (1 - self.kh * 0.01 * self.H)
    
    # 析出过程
    def Ss(self):
        """溶解度计算 - Ss"""
        T = self.T
        return self.a1 * T **2 + self.b1 * T + self.c1
    
    def Sc(self):
        """溶解度计算 - Sc"""
        T = self.T
        return self.a2 * T** 2 + self.b2 * T + self.c2
    
    def mc_out(self, mDMF_t):
        """计算mc_out值"""
        return max(0, self.mc0 - mDMF_t * self.Sc())
    
    def ms_out(self, mDMF_t):
        """计算ms_out值"""
        return max(0, PHYS_CONST['ms0'] - mDMF_t * self.Ss())
    
    # 成孔过程
    def r0(self, ms_out_val):
        """计算r0值"""
        if self.N0 <= 0 or ms_out_val <= 0:
            return 0.0
        return ((3 * ms_out_val) / (4 * pi * PHYS_CONST['rho_s'] * self.N0)) ** (1/3)
    
    def _D_(self, mc_out_val, ms_out_val, mDMF_t):
        """扩散系数计算"""
        # 黏度计算
        nita_T = self.nita * exp(self.E_nita / (PHYS_CONST['R'] * self.T))
        
        # 体积计算
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out_val, ms_out_val)
        if V_sol == 0:
            return 0.0
            
        # 体积分数计算
        fai_c = (mc_out_val / PHYS_CONST['rho_c']) / V_sol
        
        # 扩散系数计算
        r0_val = self.r0(ms_out_val)
        if r0_val == 0:
            return 0.0
            
        return (PHYS_CONST['kB'] * self.T) / (6 * pi * nita_T * (1 + 2.5 * fai_c) * r0_val)
    
    def v_average(self, mc_out_val, ms_out_val, mDMF_t):
        """平均速度计算"""
        D = self._D_(mc_out_val, ms_out_val, mDMF_t)
        return self.kv * sqrt(max(D, 0.0))  # 确保根号内非负
    
    def collision(self, t, mc_out_val, ms_out_val, mDMF_t):
        """碰撞过程计算"""
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out_val, ms_out_val)
        r0_val = self.r0(ms_out_val)
        
        if V_sol == 0 or r0_val == 0:
            return 0.0
            
        # 颗粒数密度计算
        n = (ms_out_val / (PHYS_CONST['rho_s'] * (4/3) * pi * r0_val ** 3 * V_sol)) * exp(-self.kn * t)
        
        # 碰撞频率计算
        Z = sqrt(2) * n * pi * r0_val ** 2 * self.v_average(mc_out_val, ms_out_val, mDMF_t)
        
        return self.kz * Z * (4/3) * pi * r0_val ** 3 * PHYS_CONST['rho_s']
    
    def absorb(self, mc_out_val, ms_out_val, mDMF_t, coll_absorb_sum):
        """吸收过程计算"""
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out_val, ms_out_val)
        if V_sol == 0:
            return 0.0
            
        return self.k_grow * self.v_average(mc_out_val, ms_out_val, mDMF_t) * (ms_out_val / V_sol) * coll_absorb_sum
    def termination_event(self, t, y):
        """终止条件检查"""
        current_vvap = self._vvap_(y[0], self.ms_out(y[0]), self.mc_out(y[0]))
        
        return current_vvap - PHYS_CONST['term_threshold']
    termination_event.terminal = True
    termination_event.direction = -1  # 只检测从上方穿过阈值
    def fly_equation(self, t, y):
        """定义微分方程：仅考虑DMF的蒸发过程"""
        dydt = np.zeros_like(y)
        # 这里假设ms_out和mc_out暂时为0，仅计算DMF的蒸发
        dydt[0] = -self._vvap_(y[0], self.ms_out(y[0]), self.mc_out(y[0]))
        return dydt
    
    def mDMF_end(self):
        """求解微分方程的函数"""
        # 初始条件：仅包含mDMF的初始值
        y0 = [PHYS_CONST['mDMF']]
        
        # 求解微分方程
        sol = solve_ivp(
            self.fly_equation,  # 传入微分方程函数
            (0, PHYS_CONST['t_max2']),  # 使用已定义的t_max
            y0,
            method='RK45',
            rtol=PHYS_CONST['rtol'],
            atol=PHYS_CONST['atol'],
            events=self.termination_event
        )
        
        # 检查求解是否成功
        if not sol.success:
            print(f"求解失败: {sol.message}")
            return np.nan
        
        # 返回最终时刻的mDMF值
        return sol.y[0, -1]
    

    
   
    def system_of_equations(self, t, y):
        """微分方程组定义"""
        dydt = np.zeros_like(y)
        # y0:MCOLLISION, y1: Mabsorb
        # 计算析出量
        ms_out= max(0.0, self.ms_out(self.mDMF_end()) - y[0] - y[1])
        mc_out = max(0.0, self.mc_out(self.mDMF_end()))
        
        # 计算碰撞和吸收
        dydt[0] = self.collision(t, mc_out, ms_out, self.mDMF_end())
        dydt[1] = self.absorb(mc_out,  ms_out, self.mDMF_end(), y[0] + y[1])
        
        return dydt
    
    
    


def model(T, H, SC, params):
    """主模型函数"""
    # 创建模型实例
    phys_model = PhysicalModel(T, H, SC, params)
    
    # 初始条件
    y0 = [ 0.0, 0.0]
    
    # 求解微分方程
    sol = solve_ivp(
        phys_model.system_of_equations,
        (0, PHYS_CONST['t_max2']),
        y0,
        method='RK45',
        rtol=PHYS_CONST['rtol'],
        atol=PHYS_CONST['atol'],
       
    )
    
    # 检查求解是否成功
    if not sol.success:
        print(f"求解失败: {sol.message}")
        return np.nan
        
    # 计算最终孔面积占比
    M = phys_model.kp * (sol.y[0, -1] + sol.y[1, -1])
    return M
#%%
excel_file = pd.ExcelFile('C:/Users/ASUS/Desktop/附件2.xlsx')
df = excel_file.parse('Sheet1')

# 数据预处理
df.columns = ['编号', '温度 （°C）', '湿度 (%)', '固含量 (%)', '孔面积占比 (%)']
df = df[11:].reset_index(drop=True)  # 从第12行开始取数据

# 提取数据并转换温度为开尔文
T_data = df['温度 （°C）'].astype(float).values 
H_data = df['湿度 (%)'].astype(float).values
SC_data = df['固含量 (%)'].astype(float).values
target_data = df['孔面积占比 (%)'].astype(float).values

initial_params = [
    5e-7,    # k1
    0.5,     # kh
    1e12,    # N0
    0.3,     # kz
    1e-6,    # kv
    0.5,     # k_grow
    5e4,     # kp
    1e3,     # kn
    1e-4,    # a1
    0,       # b1
    0,       # c1
    -1e-4,   # a2
    0,       # b2
    0,       # c2
    8e-4,    # nita
    8e3      # E_nita
]
lower_bounds = [
    1e-8,    # k1: min=1e-8
    0,       # kh: min=0
    1e10,    # N0: min=1e10
    0,       # kz: min=0
    1e-8,    # kv: min=1e-8
    0,       # k_grow: min=0
    1e4,     # kp: min=1e4
    1e2,     # kn: min=1e2
    0,       # a1: min=0
    -10,    # b1: 未指定下限
    -10,    # c1: 未指定下限
    -50,    # a2: 未指定下限
    -10,    # b2: 未指定下限
    -10,    # c2: 未指定下限
    5e-4,    # nita: min=5e-4
    5e3      # E_nita: min=5e3
]
upper_bounds = [
    1e-5,    # k1: max=1e-5
    1,       # kh: max=1
    1e14,    # N0: max=1e14
    1,       # kz: max=1
    1e-4,    # kv: max=1e-4
    1,       # k_grow: max=1
    1e5,     # kp: max=1e5
    1e5,     # kn: max=1e5
    1e-3,    # a1: max=1e-3
    100,    # b1: 未指定上限
    30,    # c1: 未指定上限
    0,       # a2: max=0
    30,    # b2: 未指定上限
    30,    # c2: 未指定上限
    1e-3,    # nita: max=1e-3
    1.5e4    # E_nita: max=1.5e4
]
param_names = ['k1', 'kh', 'N0', 'kz', 'kv', 'k_grow', 'kp', 'kn', 
               'a1', 'b1', 'c1', 'a2', 'b2', 'c2', 'nita', 'E_nita']#[k1, kh, N0, kz, kv, k_grow, kp, kn, a1, b1, c1, a2, b2, c2, nita, E_nita]
import matplotlib.pyplot as plt
import numpy as np
from math import cos, sin, pi, acos, atan, sqrt
import seaborn as sns
sns.set()
# Constants and parameters
POP_SIZE = 200
NUM_PARAMS = 16
NUM_GENERATIONS = 100
MUTATION_RATE = 0.1
CROSSOVER_PROB = 0.8

# Initialize population
def initialize_population(pop_size, num_params):
    return np.random.rand(pop_size, num_params)

def standerd(x,min_,max_):
    return x*(max_-min_)+min_
    

# Fitness function (RMSE)
def fitness(x):
    sum=0
    for j in range(0,len(param_names)):
        param_names[j]=standerd(x[j],lower_bounds[j],upper_bounds[j])
        
    for i in range(0,len(T_data)):
        a=model(T_data[i], H_data[i], SC_data[i], param_names)
        b=(target_data[i]-a)**2
        sum+=b
    
    return b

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