# -*- coding: utf-8 -*-
"""
Created on Sun Aug 10 12:28:25 2025

@author: ASUS
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

# 定义目标函数
def end_(x):
    T = x[0] * (50 - 30 + 273.15) + 30
    H = x[1] * 40 + 50
    SC = x[2] * 4 + 6
    return 41.33416666666666 + 13.311238166223786 * T - 2.3206031391106667 * H + 2.374920279986421 * SC - 0.17685575485557958 * T**2 + 0.023899800699975896 * T*H - 0.1678868958886094 * T*SC + 0.016351339063882843 * H**2 - 0.12788789238876305 * H*SC + 0.797495017499515 * SC**2













# 遗传算法参数设置
POPULATION_SIZE = 100  # 种群大小
GENES = 3  # 变量维度
GENERATIONS = 150  # 迭代次数
MUTATION_RATE = 0.1  # 变异率
CROSSOVER_RATE = 0.8  # 交叉率
ELITISM_RATE = 0.1  # 精英保留率

# 初始化种群
def initialize_population(size, genes):
    return np.random.rand(size, genes)  # 每个变量在[0,1]范围内

# 计算适应度（目标函数值）
def calculate_fitness(population):
    return np.array([end_(individual) for individual in population])

# 选择操作（锦标赛选择）
def select_parents(population, fitness, k=3):
    parents = []
    for _ in range(len(population)):
        # 随机选择k个个体进行锦标赛
        indices = np.random.choice(len(population), k, replace=False)
        # 选择适应度最高的个体
        winner_idx = indices[np.argmax(fitness[indices])]
        parents.append(population[winner_idx])
    return np.array(parents)

# 交叉操作（均匀交叉）
def crossover(parents, crossover_rate):
    offspring = []
    for i in range(0, len(parents), 2):
        parent1 = parents[i]
        parent2 = parents[i+1] if i+1 < len(parents) else parents[0]
        
        if np.random.rand() < crossover_rate:
            # 均匀交叉：每个基因都有50%概率来自父代1或父代2
            mask = np.random.rand(GENES) < 0.5
            child1 = np.where(mask, parent1, parent2)
            child2 = np.where(mask, parent2, parent1)
            offspring.extend([child1, child2])
        else:
            offspring.extend([parent1, parent2])
    
    # 确保后代数量与种群大小一致
    return np.array(offspring[:POPULATION_SIZE])

# 变异操作（高斯变异）
def mutate(offspring, mutation_rate):
    for i in range(len(offspring)):
        for j in range(GENES):
            if np.random.rand() < mutation_rate:
                # 高斯变异，保持在[0,1]范围内
                mutation = np.random.normal(0, 0.1)
                offspring[i][j] = np.clip(offspring[i][j] + mutation, 0, 1)
    return offspring

# 精英保留策略
def elitism(population, fitness, offspring, elite_size):
    # 选择适应度最高的精英个体
    elite_indices = np.argsort(fitness)[-elite_size:]
    elites = population[elite_indices]
    
    # 替换后代中适应度最低的个体
    offspring[0:elite_size] = elites
    return offspring

# 主遗传算法函数
def genetic_algorithm():
    # 初始化种群
    population = initialize_population(POPULATION_SIZE, GENES)
    best_fitness_history = []
    best_individual_history = []
    elite_size = int(ELITISM_RATE * POPULATION_SIZE)
    
    for generation in range(GENERATIONS):
        # 计算适应度
        fitness = calculate_fitness(population)
        
        # 记录最佳个体
        best_idx = np.argmax(fitness)
        best_fitness = fitness[best_idx]
        best_individual = population[best_idx].copy()
        
        best_fitness_history.append(best_fitness)
        best_individual_history.append(best_individual)
        
        # 选择
        parents = select_parents(population, fitness)
        
        # 交叉
        offspring = crossover(parents, CROSSOVER_RATE)
        
        # 变异
        offspring = mutate(offspring, MUTATION_RATE)
        
        # 精英保留
        population = elitism(population, fitness, offspring, elite_size)
        
        # 每10代打印一次信息
        if generation % 10 == 0:
            print(f"Generation {generation}: Best Fitness = {best_fitness:.4f}")
    
    # 最后一代的最佳个体
    final_fitness = calculate_fitness(population)
    best_final_idx = np.argmax(final_fitness)
    best_final_fitness = final_fitness[best_final_idx]
    best_final_individual = population[best_final_idx].copy()
    
    print(f"\nFinal Result:")
    print(f"Best Fitness: {best_final_fitness:.4f}")
    print(f"Optimal Solution: x1 = {best_final_individual[0]:.4f}, x2 = {best_final_individual[1]:.4f}, x3 = {best_final_individual[2]:.4f}")
    
    return best_final_individual, best_final_fitness, best_fitness_history, best_individual_history

# 可视化结果
def visualize_results(best_individual, best_fitness_history, best_individual_history):
    # 创建图形
    fig = plt.figure(figsize=(15, 10))
    
    # 1. 绘制适应度进化曲线
    ax1 = fig.add_subplot(221)
    ax1.plot(best_fitness_history)
    ax1.set_title('Best Fitness Over Generations')
    ax1.set_xlabel('Generation')
    ax1.set_ylabel('Fitness Value')
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # 2. 创建x1-x2维度的函数表面图（x3固定为最佳值）
    ax2 = fig.add_subplot(222)
    
    # 创建网格
    x = np.linspace(0, 1, 50)
    y = np.linspace(0, 1, 50)
    X, Y = np.meshgrid(x, y)
    
    # 计算函数值（x3固定为最佳值）
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = end_([X[i, j], Y[i, j], best_individual[2]])
    
    # 绘制等高线图
    contour = ax2.contourf(X, Y, Z, 20, cmap=cm.viridis)
    fig.colorbar(contour, ax=ax2, shrink=0.8)
    
    # 绘制最佳个体的进化轨迹
    history_array = np.array(best_individual_history)
    ax2.plot(history_array[:, 0], history_array[:, 1], 'r-', linewidth=1.5, alpha=0.7, label='Evolution Path')
    ax2.scatter(history_array[-1, 0], history_array[-1, 1], c='white', s=100, edgecolors='red', marker='*', label='Best Solution')
    
    ax2.set_title('Function Contour (x3 = best)')
    ax2.set_xlabel('x1')
    ax2.set_ylabel('x2')
    ax2.legend()
    
    # 3. 创建x1-x3维度的函数表面图（x2固定为最佳值）
    ax3 = fig.add_subplot(223)
    
    # 创建网格
    x = np.linspace(0, 1, 50)
    z = np.linspace(0, 1, 50)
    X, Z = np.meshgrid(x, z)
    
    # 计算函数值（x2固定为最佳值）
    Y = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Y[i, j] = end_([X[i, j], best_individual[1], Z[i, j]])
    
    # 绘制等高线图
    contour = ax3.contourf(X, Z, Y, 20, cmap=cm.plasma)
    fig.colorbar(contour, ax=ax3, shrink=0.8)
    
    # 绘制最佳个体的进化轨迹
    ax3.plot(history_array[:, 0], history_array[:, 2], 'b-', linewidth=1.5, alpha=0.7, label='Evolution Path')
    ax3.scatter(history_array[-1, 0], history_array[-1, 2], c='white', s=100, edgecolors='blue', marker='*', label='Best Solution')
    
    ax3.set_title('Function Contour (x2 = best)')
    ax3.set_xlabel('x1')
    ax3.set_ylabel('x3')
    ax3.legend()
    
    # 4. 3D可视化最佳个体的进化路径
    ax4 = fig.add_subplot(224, projection='3d')
    
    # 绘制轨迹
    ax4.plot(history_array[:, 0], history_array[:, 1], history_array[:, 2], 'g-', linewidth=1.5, alpha=0.7, label='Evolution Path')
    ax4.scatter(history_array[-1, 0], history_array[-1, 1], history_array[-1, 2], c='red', s=100, marker='*', label='Best Solution')
    
    ax4.set_title('3D Evolution Path')
    ax4.set_xlabel('x1')
    ax4.set_ylabel('x2')
    ax4.set_zlabel('x3')
    ax4.legend()
    
    plt.tight_layout()
    plt.show()

# 运行算法并可视化结果
if __name__ == "__main__":
    best_individual, best_fitness, best_fitness_history, best_individual_history = genetic_algorithm()
    visualize_results(best_individual, best_fitness_history, best_individual_history)
