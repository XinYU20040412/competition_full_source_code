# -*- coding: utf-8 -*-
"""
Created on Sat Aug 17 15:45:10 2024

@author: ASUS
"""
import matplotlib.pyplot as plt
import numpy as np
import math
from math import cos, sin, pi, acos, atan, sqrt,tan,asin,atan2
import seaborn as sns
sns.set()
from scipy.integrate import quad
from scipy.optimize import curve_fit
import pandas as pd


# np.set_printoptions(precision=4)
'''算术平均法权重'''
def arithmetic_mean(a):
    n = len(a)
    b = sum(a)
    #print('b:', b)
    # 归一化处理
    normal_a = a/b
    #print("算术平均法权重-归一化处理：")
    #print(normal_a)
    average_weight = []
    for i in range(n):
        s = sum(normal_a[i])
        #print("第{}行求和 ".format(i+1), s)
        # 平均权重
        average_weight.append(s/n)
    # print(average_weight)
    print('算术平均法权重:',np.array(average_weight))
    
    return np.array(average_weight)



'''几何平均法求权重'''
def geometric_mean(a):
    n = len(a)
    # 1表示按照行相乘，得到一个新的列向量
    b = np.prod(a, 1)
    #print(b)
    c = pow(b, 1/n)
    #print(c)
    # 归一化处理
    average_weight = c/sum(c)
    print('几何平均法权重:',average_weight)
    return average_weight


'''特征值法求权重'''
def eigenvalue(a):
    w, v = np.linalg.eig(a)
    RI=0.52
    #for i in range(len(w)):
        #print('特征值', a[i], '特征向量', v[:, i])
    index = np.argmax(w)
    w_max = np.real(w[index])
    vector = v[:, index]
    vector_final = np.transpose(np.real(vector))
    print('最大特征值:', w_max, '一致性检验CR:', (w_max-3)/2*RI)
    normalized_weight = vector_final/sum(vector_final)
    print('特征值法归一化处理后:', normalized_weight)
    return w_max, normalized_weight


'''综合平均权重'''
def average_Weight(a):
    am = arithmetic_mean(a)
    gm = geometric_mean(a)
    ev = eigenvalue(a)[1]
    aw = np.array([am, gm, ev])
    #print(aw)
    final_weight = sum(aw)/3
    #print(final_weight)
    return final_weight


a=np.array([[1,1,1/3],
            [1,1,1/3],
            [3,3,1]])
print('综合三者权重为',average_Weight(a))




















'''生成日出日落时间还有拟合数据'''

φ = math.radians(30 + 35 / 60)  # 纬度
df = pd.read_excel(r"附件.xlsx", sheet_name='Sheet1')
df2 = pd.read_excel(r"附件.xlsx", sheet_name='Sheet2')

# 获取数据
y = np.array(df.iloc[:, 1])  # P强度值
x = np.array([6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5, 13, 13.5, 14, 14.5, 15, 15.5, 16, 16.5, 17, 17.5, 18, 18.5, 19])
x_min = x.min()
x_max = x.max()
x_mid = (x_min + x_max) / 2
x = 12 + x - x_mid  # 转化为真太阳时

P = np.array(df2.iloc[:, 1])  # month光强度

# 计算日出方位角
def calculate_sunrise_azimuth(φ, n):
    δ = 23.45 * math.sin(math.radians(360 * (n + 284) / 365))
    cos_H = -math.tan(φ) * math.tan(math.radians(δ))
    H = math.degrees(math.acos(np.clip(cos_H, -1.0, 1.0)))
    
    altitude = -0.833  # 日出时太阳的高度角
    sin_A = (math.sin(math.radians(δ)) - math.sin(φ) * math.sin(math.radians(altitude))) / (math.cos(φ) * math.cos(math.radians(altitude)))
    cos_A = (math.sin(math.radians(altitude)) - math.sin(φ) * math.sin(math.radians(δ))) / (math.cos(φ) * math.cos(math.radians(H)))
    
    A = math.degrees(math.atan2(sin_A,cos_A))
    return A

# 计算每个月的日出方位角
n = [15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349]  # 日子数
A1 = [calculate_sunrise_azimuth(φ, x) for x in n]
A1 = [(90 + a) * math.pi / 180 for a in A1]  # 转换为弧度

# 计算日落方位角
A2 = [2 * math.pi - a for a in A1]

# 计算日出日落时间
def sigema(n):
    return 23.45 * math.sin(math.radians(360 * (n + 284) / 365))

δ = [sigema(x) for x in n]

st0 = []
for i in range(len(A1)):
    try:
        st = 12 + (12 / math.pi) * math.asin(np.clip(-math.sin(A1[i]) / math.cos(math.radians(δ[i])), -1.0, 1.0))
        st0.append(st)
    except ValueError as e:
        print(f"ValueError: {e} for index {i}")

print('正太阳时中日出时间为', st0)

stf = []
for i in range(len(A2)):
    try:
        st = 12 + (12 / math.pi) * math.asin(np.clip(-math.sin(A2[i]) / math.cos(math.radians(δ[i])), -1.0, 1.0))
        stf.append(st)
    except ValueError as e:
        print(f"ValueError: {e} for index {i}")

print('正太阳时中日落时间为', stf)
pm=[]
ka=[]
ki=[]
ha=[]
hi=[]
L=[]

for i in range(len(n)):#i是为了不同月份的循环
    #伸缩节点坐标
    l=[]
    fai=(30+35/60)*pi/180
    t_new=[]
    y_new=[]
    u=P[i]/P[4]
    for j in range(len(x)):#j是为了把x中的每一个值遍历才需要的循环
        t_new.append(st0[i]+(x[j]-st0[4])*(stf[i]-st0[i])/(stf[4]-st0[4]))
        y_new.append(u*y[j])
    # 定义 bihill 函数
    def bihill(x, Pm, Ka, Ki, Ha, Hi):
        return Pm / ((1 + (Ka / x)**Ha) * (1 + (x / Ki)**Hi))

    # 初始猜测
    initial_guess = [760, 8, 16, 10, 20]

    # 拟合数据
    params, _ = curve_fit(bihill, t_new, y_new, p0=initial_guess)
    Pm,Ka,Ki,Ha,Hi=params
    pm.append(Pm)
    ka.append(Ka)
    ki.append(Ki)
    ha.append(Ha)
    hi.append(Hi)
    l.append(Pm)
    l.append(Ka)
    l.append(Ki)
    l.append(Ha)
    l.append(Hi)
    L.append(l)























from functools import partial
w1,w2,w3=average_Weight(a)#权重
# Constants and parameters
POP_SIZE = 200
NUM_PARAMS = 2
NUM_GENERATIONS = 50
MUTATION_RATE = 0.1
CROSSOVER_PROB = 0.8


#初始化输入参数
n = [15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349]  
def sigema(n):
    return 23.45 * math.sin(math.radians(360 * (n + 284) / 365))
δ = [sigema(x) for x in n]
delta=[x*pi/180 for x in δ]
fai=(30+35/60)*pi/180

def bihill(x, Pm, Ka, Ki, Ha, Hi):
    return Pm / ((1 + (Ka / x)**Ha) * (1 + (x / Ki)**Hi))

# Initialize population
def initialize_population(pop_size, num_params):
    return np.random.rand(pop_size, num_params)

# Compute end-effector position
def R_inv(y,beta):
    R=np.array ([[-sin(y),   -cos(y)/sqrt(1+tan(beta)**2),    cos(y)*tan(beta)/sqrt(1+tan(beta)**2)],
                 [cos(y),    -sin(y)/sqrt(1+tan(beta)**2),    sin(y)*tan(beta)/sqrt(1+tan(beta)**2)],
                 [0,       tan(beta)/sqrt(1+tan(beta)**2),    1/sqrt(1+tan(beta)**2)]])
    R_inv=np.linalg.inv(R)#旋转转换矩阵
    return R_inv

def omega(t):#时角
    return (pi/12)*(t-12)
delta=[x*pi/180 for x in δ]
def alphas(t):#太阳仰角
    sin_alphas=sin(fai)*sin(delta[i])+cos(fai)*cos(delta[i])*cos(omega(t))
    return asin(sin_alphas)
def A(t):
    cos_A=(sin(delta[i])-sin(fai)*sin(alphas(t)))/(cos(fai)*cos(alphas(t)))
    #cos_A=(sin(alphas(t))-sin(fai)*sin(delta[i]))/(cos(fai)*cos(alphas(t)))
    #tan_A=sin_A/cos_A
    A=acos(np.clip(cos_A,-1,1))
    if t<12:
        return A
    return 2*pi-A

def Point(t):
    aa=np.array([-cos(A(t)),sin(A(t)),tan(alphas(t))])
    bb=np.array([aa[0]/sqrt(1+aa[2]**2),aa[1]/sqrt(1+aa[2]**2),aa[2]/sqrt(1+aa[2]**2)])
    return bb
def P_new(t,y,beta):
    return np.dot(R_inv(y,beta),Point(t))
def cos_zf(t,y,beta):
    return P_new(t,y,beta)[2]
def power(t,y,beta,params,st0_,stf_):
    Pm,Ka,Ki,Ha,Hi=params
    power_val=bihill(t, Pm, Ka, Ki, Ha, Hi)*cos_zf(t,y,beta)
    if power_val<0:
        return 0
    return power_val
    
def quad_(t,y,beta,params,st0,stf):
    result, error = quad(power(t,y,beta,params), st0, stf)
    return result
#def T_morning(x):
    
    
#def T_atfernoon(x):
# Fitness function (RMSE)
def fitness(x):
    y,beta=x
    y=(y*180-90)*pi/180
    beta=beta*pi/2
    results=[]
    for i in [12,1,2]:
        params=L[i-1]
        st0_=st0[i-1]
        stf_=stf[i-1]
        result, error=quad(power,st0_,stf_, args=(y,beta,params,st0_,stf_))#积分值
        results.append(result)
    result=sum(results)/len(results)
    return result
    


import seaborn as sns

# Tournament selection for maximization
def tournament_selection(population, fitness_scores, tournament_size=4):
    selected_parents = []
    pop_size = len(population)
    
    for _ in range(pop_size):
        tournament_indices = np.random.choice(pop_size, size=tournament_size, replace=False)
        tournament_fitness = fitness_scores[tournament_indices]
        selected_parents.append(population[tournament_indices[np.argmax(tournament_fitness)]])
        
    return np.array(selected_parents)

# Single-point crossover
def crossover(parents, crossover_prob=0.7):
    if np.random.rand() < crossover_prob:
        crossover_point = np.random.randint(1, len(parents[0]))
        child1 = np.concatenate([parents[0][:crossover_point], parents[1][crossover_point:]])
        child2 = np.concatenate([parents[1][:crossover_point], parents[0][crossover_point:]])
    else:
        child1, child2 = parents[0].copy(), parents[1].copy()
    
    return child1, child2

# Mutation
def mutate(child, mutation_rate=0.01):
    for i in range(len(child)):
        if np.random.rand() < mutation_rate:
            child[i] = np.random.rand()
    return child

# Genetic algorithm
def genetic_algorithm(num_generations, pop_size, num_params, fitness):
    population = initialize_population(pop_size, num_params)
    best_fitness_history = []
    
    for generation in range(num_generations):
        fitness_scores = np.array([fitness(x) for x in population])
        best_fitness = np.max(fitness_scores)  # Change to max
        best_individual = population[np.argmax(fitness_scores)]  # Change to max
        best_fitness_history.append(best_fitness)
        
        next_population = [best_individual]  # Elitism: preserve the best individual
        
        while len(next_population) < pop_size:
            parents = tournament_selection(population, fitness_scores)
            child1, child2 = crossover(parents)
            child1 = mutate(child1)
            child2 = mutate(child2)
            next_population.extend([child1, child2])
        
        population = np.array(next_population[:pop_size])
    
    # Final best individual and fitness
    final_fitness_scores = np.array([fitness(x) for x in population])
    best_individual = population[np.argmax(final_fitness_scores)]  # Change to max
    best_fitness = np.max(final_fitness_scores)  # Change to max
    
    # Create plot
    plt.figure(figsize=(8, 6))
    
    # Plot data using Seaborn's lineplot
    sns.lineplot(x=range(1, len(best_fitness_history) + 1), y=best_fitness_history, marker='o', color='b')
    
    # Set labels and title
    plt.xlabel('Generation')
    plt.ylabel('Fitness')
    plt.title('winter energy optimization data')
    
    # Show grid
    plt.grid(True)
    
    # Adjust layout
    plt.tight_layout()
    
    # Show plot
    plt.show()

    return best_individual, best_fitness, best_fitness_history

# Run the genetic algorithm
best_individual, best_fitness, best_fitness_history = genetic_algorithm(NUM_GENERATIONS, POP_SIZE, NUM_PARAMS,fitness)
gamma,beta=best_individual
gamma=(gamma*180-90)
beta=beta*90
print("最优水平角为:",gamma )
print('最优仰角为：',beta)
print("最大能量:", best_fitness)



















