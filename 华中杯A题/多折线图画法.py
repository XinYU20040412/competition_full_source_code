# -*- coding: utf-8 -*-
"""
Created on Sun Aug 18 13:53:09 2024

@author: ASUS
"""
#共享x坐标轴法
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 读取 Excel 文件
df = pd.read_excel(r"C:\Users\ASUS\Desktop\results.xlsx")
pm = df.iloc[:, 4]  # Pm
ka = df.iloc[:, 5]  # Ka
ki = df.iloc[:, 6]  # Ki
ha = df.iloc[:, 7]  # Ha
hi = df.iloc[:, 8]  # Hi

x = range(1, 13)

# 创建图形对象
fig, ax1 = plt.subplots()

# 绘制第一个坐标轴的折线图
sns.lineplot(x=x, y=hi, color='brown', marker='X', label='Hi', ax=ax1)

sns.lineplot(x=x, y=ka, color='red', marker='s', label='Ka', ax=ax1)
sns.lineplot(x=x, y=ki, color='yellow', marker='^', label='Ki', ax=ax1)
sns.lineplot(x=x, y=ha, color='green', marker='P', label='Ha', ax=ax1)

# 设置第一个坐标轴的标签
ax1.set_xlabel('月份')
ax1.set_ylabel('Hi, Ka, Ki, Ha')
ax1.legend(loc='upper left')

# 创建第二个坐标轴共享x轴
ax2 = ax1.twinx()
sns.lineplot(x=x, y=pm, color='blue', marker='o', label='Pm', ax=ax2)
ax2.set_ylabel('Pm')
ax2.legend(loc='upper right')

# 添加标题
plt.title('各个拟合参数随月份变化图')

# 显示图形
plt.show()



#%%对数刻度
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 读取 Excel 文件
df = pd.read_excel(r"C:\Users\ASUS\Desktop\results.xlsx")
pm = df.iloc[:, 4]  # Pm
ka = df.iloc[:, 5]  # Ka
ki = df.iloc[:, 6]  # Ki
ha = df.iloc[:, 7]  # Ha
hi = df.iloc[:, 8]  # Hi

x = range(1, 13)

# 创建图形对象
plt.figure(figsize=(10, 6))

# 绘制折线图
sns.lineplot(x=x, y=pm, color='blue', marker='o', label='Pm')
sns.lineplot(x=x, y=ka, color='red', marker='s', label='Ka')
sns.lineplot(x=x, y=ki, color='yellow', marker='^', label='Ki')
sns.lineplot(x=x, y=ha, color='green', marker='P', label='Ha')
sns.lineplot(x=x, y=hi, color='brown', marker='X', label='Hi')

# 设置对数刻度
plt.yscale('log')

# 添加标题和标签
plt.title('各个拟合参数随月份变化图（对数刻度）')
plt.xlabel('月份')
plt.ylabel('具体参数')
plt.legend()

# 显示图形
plt.show()
#%%标准化
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# 读取 Excel 文件
df = pd.read_excel(r"C:\Users\ASUS\Desktop\results.xlsx")
pm = df.iloc[:, 4].values  # Pm
ka = df.iloc[:, 5].values  # Ka
ki = df.iloc[:, 6].values  # Ki
ha = df.iloc[:, 7].values  # Ha
hi = df.iloc[:, 8].values  # Hi

x = range(1, 13)

# 标准化数据
scaler = StandardScaler()
pm_scaled = scaler.fit_transform(pm.reshape(-1, 1)).flatten()
ka_scaled = scaler.fit_transform(ka.reshape(-1, 1)).flatten()
ki_scaled = scaler.fit_transform(ki.reshape(-1, 1)).flatten()
ha_scaled = scaler.fit_transform(ha.reshape(-1, 1)).flatten()
hi_scaled = scaler.fit_transform(hi.reshape(-1, 1)).flatten()

# 创建图形对象
plt.figure(figsize=(10, 6))

# 绘制折线图
sns.lineplot(x=x, y=pm_scaled, color='blue', marker='o', label='Pm')
sns.lineplot(x=x, y=ka_scaled, color='red', marker='s', label='Ka')
sns.lineplot(x=x, y=ki_scaled, color='yellow', marker='^', label='Ki')
sns.lineplot(x=x, y=ha_scaled, color='green', marker='P', label='Ha')
sns.lineplot(x=x, y=hi_scaled, color='brown', marker='X', label='Hi')

# 添加标题和标签
plt.title('各个拟合参数随月份变化图（标准化）')
plt.xlabel('月份')
plt.ylabel('标准化后的参数')
plt.legend()

# 显示图形
plt.show()
#%%%分面图
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 读取 Excel 文件
df = pd.read_excel(r"C:\Users\ASUS\Desktop\results.xlsx")

# 将数据转化为长格式
df_melted = pd.melt(df, value_vars=['Pm', 'Ka', 'Ki', 'Ha', 'Hi'], var_name='Parameter', value_name='Value')

# 创建图形对象
g = sns.FacetGrid(df_melted, col='Parameter', col_wrap=3, sharey=False, height=4, aspect=1.5)

# 绘制每个子图
g.map_dataframe(sns.lineplot, x=df.index + 1, y='Value', marker='o', palette='tab10')

# 自定义 X 轴刻度
for ax in g.axes.flat:
    ax.set_xticks(df.index + 1)
    ax.set_xticklabels([str(i) for i in df.index + 1])

# 设置标题和标签
g.set_axis_labels('月份', '参数值')
g.set_titles(col_template="{col_name}")
plt.subplots_adjust(top=0.9)
g.fig.suptitle('各个拟合参数随月份变化图（分面图）')

# 显示图形
plt.show()

