# -*- coding: utf-8 -*-
"""
Created on Sun Aug 10 11:38:24 2025

@author: ASUS
"""

import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# 设置图片清晰度
plt.rcParams['figure.dpi'] = 300

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['axes.unicode_minus'] = False

# 读取文件
excel_file = pd.ExcelFile('C:/Users/ASUS/Desktop/附件2.xlsx')
# 获取对应工作表中数据
df = excel_file.parse('Sheet1')

# 提取第 12 行(index=11)至第 38 行(index=37)中`Unnamed: 1`列至`Unnamed: 3`列作为自变量 X
X = df.loc[11:37, 'Unnamed: 1':'Unnamed: 3']

# 设置表头
X.columns = ['温度 （°C）', '湿度 (%)', '固含量 (%)']

# 提取第 12 行(index=11)至第 38 行(index=37)中`Unnamed: 4`列作为因变量 y
y = df.loc[11:37, 'Unnamed: 4']
y.name = '孔面积占比 (%)'

# 生成多项式特征，这里设置多项式的次数为 2
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

# 创建线性回归模型
model = LinearRegression()

# 拟合模型
model.fit(X_poly, y)

# 在训练集上进行预测
y_pred = model.predict(X_poly)

# 计算误差指标
r2 = r2_score(y, y_pred)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)

print(f'决定系数 R^2：{r2}')
print(f'均方误差 MSE：{mse}')
print(f'均方根误差 RMSE：{rmse}')

# 预测 - 真实对照图
plt.figure(figsize=(10, 6))
plt.plot(range(len(y)), y, label='真实值', marker='o')
plt.plot(range(len(y_pred)), y_pred, label='预测值', marker='x')
plt.xlabel('样本编号')
plt.xticks(rotation=45)
plt.ylabel('孔面积占比 (%)')
plt.title('预测 - 真实对照图')
plt.legend()
plt.show()