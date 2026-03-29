# -*- coding: utf-8 -*-
"""
Created on Fri Aug 16 11:14:19 2024

@author: ASUS
"""
'''非线性拟合'''




import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import pandas as pd

# 读取 Excel 文件
df = pd.read_excel(r"C:\Users\ASUS\Desktop\数学建模\华中杯A题\A题\附件.xlsx", sheet_name='Sheet1')

# 获取数据
y = np.array(df.iloc[:, 1])  # P强度值
x = np.array([6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5, 13, 13.5, 14, 14.5, 15, 15.5, 16, 16.5, 17, 17.5, 18, 18.5, 19])
x_min=x.min()
x_max=x.max()
x_mid=(x_min+x_max)/2
x=12+x-x_mid
print(x)
# 定义 bihill 函数
def bihill(x, Pm, Ka, Ki, Ha, Hi):
    return Pm / ((1 + (Ka / x)**Ha) * (1 + (x / Ki)**Hi))

# 初始猜测
initial_guess = [760, 8, 16, 10, 20]

# 拟合数据
params, _ = curve_fit(bihill, x, y, p0=initial_guess)

# 输出参数
Pm, Ka, Ki, Ha, Hi = params
print("Fitted parameters (Pm, Ka, Ki, Ha, Hi):")
print(f"Pm = {Pm}")
print(f"Ka = {Ka}")
print(f"Ki = {Ki}")
print(f"Ha = {Ha}")
print(f"Hi = {Hi}")

# 绘制结果
plt.plot(x, y, 'b-', label='Data')
plt.plot(x, bihill(x, *params), 'r-', label='Fit')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()

