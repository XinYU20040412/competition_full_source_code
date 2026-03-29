# -*- coding: utf-8 -*-
"""
Created on Sun Aug 10 09:16:12 2025

@author: ASUS
"""

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from math import sqrt, pi, exp
import matplotlib.pyplot as plt
import seaborn as sns
from lmfit import minimize, Parameters, report_fit
import time
from datetime import timedelta

# 设置中文字体
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
sns.set(font_scale=1.2)
sns.set_style("whitegrid")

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
    't_max1': 36000,         # 最大积分时间
    't_max2': 3600,
    'rtol': 1e-5,            # 相对容差
    'atol': 1e-8             # 绝对容差
}

class PhysicalModel:
    """物理模型封装类"""
    
    def __init__(self, T, H, SC, params):
        # 初始化参数，一次计算多次使用
        self.T = T + 273.15  # 转换为开尔文温度
        self.H = H
        self.SC = SC
        self.params = params
        self.mc0 = SC * 0.01 * 3e-2  # 预计算常数
        
        # 解析参数
        (self.k1, self.kh, self.N0, self.kz, self.kv, self.k_grow, 
         self.kp, self.kn, self.a1, self.b1, self.c1, self.a2, 
         self.b2, self.c2, self.nita, self.E_nita) = params
        
        
    def _calc_volumes(self, mDMF_t, mc_out_val, ms_out):
        """计算体积相关参数，避免重复计算"""
        VDMF = mDMF_t / PHYS_CONST['rho_DMF']
        V_S = (PHYS_CONST['ms0'] - ms_out) / PHYS_CONST['rho_s']  # 剩余环丁砜体积
        Vc = (self.mc0 - mc_out_val) / PHYS_CONST['rho_c']
        V_sol = Vc + V_S + VDMF
        return Vc, VDMF, V_sol
    
    # 蒸发阶段
    def _vvap_(self, mDMF_t, ms_out, mc_out):
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out, ms_out)
        if V_sol < 1e-12:  # 避免除以零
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
        if V_sol < 1e-12:
            return 0.0
            
        # 体积分数计算
        fai_c = (mc_out_val / PHYS_CONST['rho_c']) / V_sol
        
        # 扩散系数计算
        r0_val = self.r0(ms_out_val)
        if r0_val < 1e-12:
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
        
        if V_sol < 1e-12 or r0_val < 1e-12:
            return 0.0
            
        # 颗粒数密度计算
        n = (ms_out_val / (PHYS_CONST['rho_s'] * (4/3) * pi * r0_val ** 3 * V_sol)) * exp(-self.kn * t)
        
        # 碰撞频率计算
        Z = sqrt(2) * n * pi * r0_val ** 2 * self.v_average(mc_out_val, ms_out_val, mDMF_t)
        
        return self.kz * Z * (4/3) * pi * r0_val ** 3 * PHYS_CONST['rho_s']
    
    def absorb(self, mc_out_val, ms_out_val, mDMF_t, coll_absorb_sum):
        """吸收过程计算"""
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out_val, ms_out_val)
        if V_sol < 1e-12:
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
            return np.nan
        
        # 返回最终时刻的mDMF值
        return sol.y[0, -1]
    
    def system_of_equations(self, t, y):
        """微分方程组定义"""
        dydt = np.zeros_like(y)
        # y0:MCOLLISION, y1: Mabsorb
        # 计算析出量
        ms_out = max(0.0, self.ms_out(self.mDMF_end()) - y[0] - y[1])
        mc_out = max(0.0, self.mc_out(self.mDMF_end()))
        
        # 计算碰撞和吸收
        dydt[0] = self.collision(t, mc_out, ms_out, self.mDMF_end())
        dydt[1] = self.absorb(mc_out, ms_out, self.mDMF_end(), y[0] + y[1])
        
        return dydt


def model(T, H, SC, params):
    """主模型函数"""
    # 创建模型实例
    phys_model = PhysicalModel(T, H, SC, params)
    
    # 初始条件
    y0 = [0.0, 0.0]
    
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
        return np.nan
        
    # 计算最终孔面积占比
    M = phys_model.kp * (sol.y[0, -1] + sol.y[1, -1])
    return M


def residual(params, T, H, SC, target):
    """残差函数：计算模型预测值与实际值的差异"""
    # 提取参数
    param_list = [
        params['k1'], params['kh'], params['N0'], params['kz'], 
        params['kv'], params['k_grow'], params['kp'], params['kn'],
        params['a1'], params['b1'], params['c1'], params['a2'],
        params['b2'], params['c2'], params['nita'], params['E_nita']
    ]
    
    # 计算每个数据点的残差
    residuals = []
    for i in range(len(T)):
        try:
            pred = model(T[i], H[i], SC[i], param_list)
            # 处理异常情况
            if np.isnan(pred) or np.isinf(pred):
                residuals.append(100)  # 异常值给予大的残差惩罚
            else:
                residuals.append(pred - target[i])
        except:
            residuals.append(100)  # 异常值给予大的残差惩罚
    
    return np.array(residuals)


def load_data():
    """加载并预处理数据"""
    try:
        # 加载数据
        excel_file = pd.ExcelFile('C:/Users/ASUS/Desktop/附件2.xlsx')
        df = excel_file.parse('Sheet1')
        
        # 数据预处理
        df.columns = ['编号', '温度 （°C）', '湿度 (%)', '固含量 (%)', '孔面积占比 (%)']
        df = df[11:].reset_index(drop=True)  # 从第12行开始取数据
        
        # 提取数据并转换温度为摄氏度（模型内部会转为开尔文）
        T_data = df['温度 （°C）'].astype(float).values 
        H_data = df['湿度 (%)'].astype(float).values
        SC_data = df['固含量 (%)'].astype(float).values
        target_data = df['孔面积占比 (%)'].astype(float).values
        
        # 过滤无效数据
        valid_mask = ~np.isnan(T_data) & ~np.isnan(H_data) & ~np.isnan(SC_data) & ~np.isnan(target_data)
        
        print(f"加载数据成功，有效样本数: {np.sum(valid_mask)}/{len(T_data)}")
        return (T_data[valid_mask], H_data[valid_mask], 
                SC_data[valid_mask], target_data[valid_mask])
    except Exception as e:
        print(f"数据加载错误: {e}")
        # 使用示例数据避免程序崩溃
        return (np.array([50, 60, 70, 80]), np.array([30, 40, 50, 60]), 
                np.array([10, 15, 20, 25]), np.array([25, 30, 35, 40]))


def main():
    """主函数：执行参数拟合"""
    start_time = time.time()
    
    # 加载数据
    T_data, H_data, SC_data, target_data = load_data()
    
    # 创建参数对象
    params = Parameters()
    
    # 添加参数并设置初始值和边界
    params.add('k1', value=5e-7, min=1e-8, max=1e-5)
    params.add('kh', value=0.5, min=0, max=1)
    params.add('N0', value=1e12, min=1e10, max=1e14)
    params.add('kz', value=0.3, min=0, max=1)
    params.add('kv', value=1e-6, min=1e-8, max=1e-4)
    params.add('k_grow', value=0.5, min=0, max=1)
    params.add('kp', value=5e4, min=1e4, max=1e5)
    params.add('kn', value=1e3, min=1e2, max=1e5)
    params.add('a1', value=1e-4, min=0, max=1e-3)
    params.add('b1', value=0, min=-10, max=100)
    params.add('c1', value=0, min=-10, max=30)
    params.add('a2', value=-1e-4, min=-50, max=0)
    params.add('b2', value=0, min=-10, max=30)
    params.add('c2', value=0, min=-10, max=30)
    params.add('nita', value=8e-4, min=5e-4, max=1e-3)
    params.add('E_nita', value=8e3, min=5e3, max=1.5e4)
    
    # 执行最小化
    print("\n开始参数拟合...")
    result = minimize(residual, params, args=(T_data, H_data, SC_data, target_data),
                      method='leastsq', max_nfev=1000)  # 最小二乘法
    
    # 计算耗时
    elapsed_time = time.time() - start_time
    print(f"\n拟合完成，耗时: {timedelta(seconds=int(elapsed_time))}")
    
    # 输出拟合结果
    report_fit(result)
    
    # 计算预测值
    best_params = [
        result.params['k1'].value, result.params['kh'].value, result.params['N0'].value,
        result.params['kz'].value, result.params['kv'].value, result.params['k_grow'].value,
        result.params['kp'].value, result.params['kn'].value, result.params['a1'].value,
        result.params['b1'].value, result.params['c1'].value, result.params['a2'].value,
        result.params['b2'].value, result.params['c2'].value, result.params['nita'].value,
        result.params['E_nita'].value
    ]
    
    # 计算预测值
    predictions = []
    for i in range(len(T_data)):
        pred = model(T_data[i], H_data[i], SC_data[i], best_params)
        predictions.append(pred)
    
    # 绘制预测值与实际值对比图
    plt.figure(figsize=(10, 6))
    plt.scatter(range(len(target_data)), target_data, label='实际值', color='blue', s=80)
    plt.scatter(range(len(predictions)), predictions, label='预测值', color='red', marker='x', s=80)
    plt.xlabel('样本索引')
    plt.ylabel('孔面积占比 (%)')
    plt.title('模型预测值与实际值对比')
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    # 绘制残差图
    residuals = np.array(predictions) - np.array(target_data)
    plt.figure(figsize=(10, 6))
    sns.histplot(residuals, kde=True)
    plt.axvline(x=0, color='r', linestyle='--')
    plt.xlabel('残差')
    plt.ylabel('频数')
    plt.title('残差分布')
    plt.tight_layout()
    plt.show()
    
    # 绘制拟合曲线（按温度）
    if len(T_data) > 0:
        plt.figure(figsize=(10, 6))
        sorted_indices = np.argsort(T_data)
        plt.plot(T_data[sorted_indices], target_data[sorted_indices], 'bo-', label='实际值')
        plt.plot(T_data[sorted_indices], np.array(predictions)[sorted_indices], 'rx-', label='预测值')
        plt.xlabel('温度 (°C)')
        plt.ylabel('孔面积占比 (%)')
        plt.title('温度与孔面积占比关系')
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    return result.params


if __name__ == "__main__":
    best_params = main()
