# -*- coding: utf-8 -*-
"""
Created on Sat Aug 17 11:14:28 2024

@author: ASUS
"""
from matplotlib import rcParams

rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['SimHei']  # 例如使用 'SimHei' 字体
from scipy.integrate import quad
from scipy.optimize import curve_fit
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import pi,cos,sin,asin,acos,tan,atan,sqrt,atan2
# 定义纬度，转换为弧度
φ = math.radians(30 + 35 / 60)  # 纬度

# 读取 Excel 文件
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
'''from math import sin,cos,acos,asin,pi
import numpy as np
n = [15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349]  # 日子数
def sunrise(n):
    fai=(30+35/60)*pi/180
    cigema=23.45*sin(2*pi*(284+n)/365)
    cosA=sin(cigema)/cos(fai)
    return acos(cosA)
A1=[sunrise(x) for x in n]
print(A1)'''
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
QUAD=[]

#%%第二种，密密麻麻绘图尝试

for i in range(len(n)):#i是为了不同月份的循环
    #伸缩节点坐标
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
    # 绘制结果
    if i ==0:
        plt.plot(t_new, y_new, 'b-',label='原始数据')
        plt.plot(x, bihill(x, *params), 'r-',label='拟合')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.legend()
        plt.show()
    else:
        plt.plot(t_new, y_new, 'b-')
        plt.plot(x, bihill(x, *params), 'r-')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.legend()
        plt.show()
    
       
    a=[20,40,60]
    beta=[(90-x)*pi/180 for x in a ]
    l=[]
    quad_=[]
    for k in range(len(a)):    
        
        R=np.array ([[0,-cos(beta[k]),sin(beta[k])],
                     [1,0,0],
                     [0,sin(beta[k]),cos(beta[k])]])
        R_inv=np.linalg.inv(R)#旋转转换矩阵
        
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
            return acos(np.clip(cos_A,-1,1))
        
        def Point(t):
            aa=np.array([-cos(A(t)),sin(A(t)),tan(alphas(t))])
            bb=np.array([aa[0]/sqrt(1+aa[2]**2),aa[1]/sqrt(1+aa[2]**2),aa[2]/sqrt(1+aa[2]**2)])
            return bb
        def P_new(t):
            return np.dot(R_inv,Point(t))
        def cos_zf(t):
            return P_new(t)[2]
        def power(t):
            return bihill(t, Pm, Ka, Ki, Ha, Hi)*cos_zf(t)
        t=np.linspace(st0[i],stf[i],1000)
        power_=[power(x)for x in t]
        # 计算积分
        result, error = quad(power, st0[i], stf[i])
        quad_.append(result)
        l.append(max(power_))
    L.append(l)
    QUAD.append(quad_)
        
        
                
print('板子的三个仰角在12个季节晴天的最大光照强度功率：')
print(L)
print('板子的三个仰角在12个季节晴天的总光照日能量：')
print(QUAD)

"""            绘制结果图，分析数据
            for j in range(len(t)):
                print(power(t[j]))
            x=[]
            y=[]
            z=[]
            for j in range(len(t)):
                x.append(P_new(t[j])[0])
                y.append(P_new(t[j])[1])
                z.append(P_new(t[j])[2])
            
            import numpy as np
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
            
            
            
            # 创建图形和三维坐标轴
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
            
            # 绘制三维散点图
            ax.scatter(x, y, z)
            
            # 设置轴标签
            ax.set_xlabel('X Label')
            ax.set_ylabel('Y Label')
            ax.set_zlabel('Z Label')
            
            plt.show()
            
     """       
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            