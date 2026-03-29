# -*- coding: utf-8 -*-
"""
Created on Sun Aug 10 12:41:39 2025

@author: ASUS
"""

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
def fitness(x):
    
    T = x[0] * (50 - 30 + 273.15) + 30
    H = x[1] * 40 + 50
    SC = x[2] * 4 + 6
    a=41.33416666666666 + 13.311238166223786 * T - 2.3206031391106667 * H + 2.374920279986421 * SC - 0.17685575485557958 * T**2 + 0.023899800699975896 * T*H - 0.1678868958886094 * T*SC + 0.016351339063882843 * H**2 - 0.12788789238876305 * H*SC + 0.797495017499515 * SC**2
    return -a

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
