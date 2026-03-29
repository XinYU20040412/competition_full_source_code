# -*- coding: utf-8 -*-
"""
Created on Sat Aug 17 20:12:23 2024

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






#%%

'''生成日出日落时间还有拟合数据'''

φ = math.radians(30 + 35 / 60)  # 纬度
df = pd.read_excel(r"C:\Users\ASUS\Desktop\数学建模\华中杯A题\A题\附件.xlsx", sheet_name='Sheet1')
df2 = pd.read_excel(r"C:\Users\ASUS\Desktop\数学建模\华中杯A题\A题\附件.xlsx", sheet_name='Sheet2')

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




#%%
w1,w2,w3=average_Weight(a)#权重
# Constants and parameters
POP_SIZE = 100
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
    else:
        return 2*pi-A

def Point(t):
    aa=np.array([-cos(A(t)),sin(A(t)),tan(alphas(t))])
    bb=np.array([aa[0]/sqrt(1+aa[2]**2),aa[1]/sqrt(1+aa[2]**2),aa[2]/sqrt(1+aa[2]**2)])
    return bb
def P_new(t,y,beta):
    return np.dot(R_inv(y,beta),Point(t))
def cos_zf(t,y,beta):
    return P_new(t,y,beta)[2]
def power(t,y,beta,params):
    Pm,Ka,Ki,Ha,Hi=params
    return bihill(t, Pm, Ka, Ki, Ha, Hi)*cos_zf(t,y,beta)
def quad_(t,y,beta,params,st0,stf):
    result, error = quad(power(t,y,beta,params), st0, stf)
    return result







#def T_morning(x):
#找零点
def find_sign_changes(x, y):
    """寻找函数值变号的区间"""
    sign_changes = []
    for i in range(len(y) - 1):
        if y[i] * y[i + 1] < 0:  # 变号
            sign_changes.append((x[i], x[i + 1]))
    return sign_changes

def bisection_method(f, a, b, tol=1e-5, max_iter=100):
    """二分法求解零点"""
    for _ in range(max_iter):
        c = (a + b) / 2
        if abs(f(c)) < tol or (b - a) / 2 < tol:
            return c
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
    raise ValueError("Bisection method did not converge")

def find_null_point(fun,bound):#fun:待求函数,bound:定义域(写成区间形式)
    # 区间设置
    a, b = bound[0], bound[1]
    n = 50  # 等分数
    x = np.linspace(a, b, n)
    y = fun(x)

    # 寻找变号区间
    sign_changes = find_sign_changes(x, y)
    
    # 使用二分法求解零点
    zeros = []
    for interval in sign_changes:
        zero = bisection_method(fun, interval[0], interval[1])
        zeros.append(zero)  
#def T_atfernoon(x):
# Fitness function (RMSE)
"""np.where求解方程
def fitness(x):
    #求总E
    y,beta=x
    y=(y*180-90)*pi/180
    beta=beta*pi/2
    i=5
    params=L[i-1]
    st0_=st0[i-1]
    stf_=stf[i-1]
    E, error=quad(power,st0_,stf_, args=(y,beta,params))#积分值
    #求上午要的目标时间
    
    t_= np.linspace(st0_, stf_, 10000)  # 在 [st0, stf] 范围内生成 10000 个 t 值
    
    power_1= [power(t, y, beta, params)-150 for t in t_]
    
    st1=find_sign_changes(t_, power_1)
    st1=min(st1)
    Tam=12-st1
    #求解下午的目标时间
    power_2 = [power(t, y, beta, params)-100 for t in t_]
    
    st2=find_sign_changes(t_, power_2)
    st2=np.array(st2)
    st2=max(st2)
    Tpm=st2-12
    return w1*Tam*600+Tpm*w2*600+w3*E
""" 
E_best=[]
gamma_best=[]
beta_best=[]
T_best=[]
for i in range(12) :
    params = L[i]
    st0_ = st0[i]
    stf_ = stf[i]
    def E(x):
        # 求总E
        y, beta = x
        y = (y * 180 - 90) * np.pi / 180
        beta = beta * np.pi / 2    
        E, error = quad(power, st0_, stf_, args=(y, beta, params))  # 积分值
        return E
    def Tam(x):
        y, beta = x
        # 求上午要的目标时间
        t_ = np.linspace(st0_, 12, 100)  # 在 [st0, stf] 范围内生成 10000 个 t 值
       
        power_1 = [power(t, y, beta, params) - 150 for t in t_]
        
        st1 = find_sign_changes(t_, power_1)
        if st1:
            st1 = min(interval[0] for interval in st1)
            Tam = 12 - st1
        else:
            Tam = 12 -st0_ # 或者你可以设置一个默认值，取决于具体需求
        return Tam
    def Tpm(x):
        # 求解下午的目标时间
        y, beta = x
        t_2= np.linspace(12, stf_, 100)
        power_2 = [power(t, y, beta, params) - 100 for t in t_2]
        
        st2 = find_sign_changes(t_2, power_2)
        if st2:
            st2 = max(interval[1] for interval in st2)
            Tpm = st2 - 12
        else:
            Tpm = stf_-12 # 或者你可以设置一个默认值，取决于具体需求
        return Tpm
    def fitness(x):
        return w1 * Tam(x) * 600 + Tpm(x) * w2 * 600 + w3 * E(x)
    
    
    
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
        """
        # Create plot
        plt.figure(figsize=(8, 6))
        
        # Plot data using Seaborn's lineplot
        sns.lineplot(x=range(1, len(best_fitness_history) + 1), y=best_fitness_history, marker='o', color='b')
        
        # Set labels and title
        plt.xlabel('Generation')
        plt.ylabel('Fitness')
        plt.title('Fitness Change in Genetic Algorithm')
        
        # Show grid
        plt.grid(True)
        
        # Adjust layout
        plt.tight_layout()
        
        # Show plot
        plt.show()
        """
        return best_individual, best_fitness, best_fitness_history
    
    # Run the genetic algorithm
    best_individual, best_fitness, best_fitness_history = genetic_algorithm(NUM_GENERATIONS, POP_SIZE, NUM_PARAMS,fitness)
    gamma,beta=best_individual
    gamma=(gamma*180-90)
    beta=beta*90
    gamma_best.append(gamma)
    beta_best.append(beta)
    E_best.append(E(best_individual))
    T_best.append(Tam(best_individual)+Tpm(best_individual))
    print(f'第{i+1}月')
    print("最优水平角为:",gamma )
    print('最优仰角为：',beta)
    print("最大能量:", E(best_individual))
    #print('上午大于150W的日照时间（h）：',Tam(best_individual))
    #print('下午大于100W的日照时间（h）',Tpm(best_individual))
print('日均总能量为：',np.mean(E_best))
print('平均水平转角为：',np.mean(gamma_best))
print('平均仰角为：',np.mean(beta_best))
print('效率总时长:',np.mean(T_best))
months=[1,2,3,4,5,6,7,8,9,10,11,12]    
#%%
#绘制四合图
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from matplotlib import rcParams
sns.set()  # 设置风格
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['SimHei']  # 例如使用 'SimHei' 字体
# 假设数据


# 设置分辨率
plt.rcParams['figure.dpi'] = 200  # 分辨率

# 设置多图像的图片位置
fig, ((ax0, ax1), (ax2, ax3)) = plt.subplots(nrows=2, ncols=2, figsize=(14, 10))

# 绘制第一张图1/4
sns.scatterplot(x=months, y=gamma_best, ax=ax0, color='dodgerblue', s=100, alpha=0.7, edgecolor=None)
ax0.set_title('水平角12个月最优值')
ax0.set_xlabel('月份')
ax0.set_ylabel('最优值')

# 绘制第二张图2/4
sns.scatterplot(x=months, y=beta_best, ax=ax1, color='coral', s=100, alpha=0.7, edgecolor=None)
ax1.set_title('板仰角12个月最优值')
ax1.set_xlabel('月份')
ax1.set_ylabel('最优值')

# 绘制第三张图3/4
sns.scatterplot(x=months, y=E_best, ax=ax2, color='forestgreen', s=100, alpha=0.7, edgecolor=None)
ax2.set_title('12个月的最优能量')
ax2.set_xlabel('月份')
ax2.set_ylabel('最优能量')

# 绘制第四张图4/4
sns.scatterplot(x=months, y=T_best, ax=ax3, color='purple', s=100, alpha=0.7, edgecolor=None)
ax3.set_title('12个月的效率日照时长')
ax3.set_xlabel('月份')
ax3.set_ylabel('效率日照时长')

# 调整布局
fig.tight_layout()
plt.show()























