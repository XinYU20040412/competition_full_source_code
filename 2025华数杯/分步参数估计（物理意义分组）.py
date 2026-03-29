# -*- coding: utf-8 -*-
"""
Created on Sun Aug 10 10:05:16 2025

@author: ASUS
"""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp
from math import sqrt, pi, exp
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
sns.set(font_scale=1.2)

# 物理模型和常数（同之前的定义）
PHYS_CONST = {
    'R': 8.314,
    'kB': 1.38e-23,
    'ms0': 6e-3,
    'rho_s': 1.26e3,
    'mDMF': 24e-3,
    'rho_DMF': 0.944e3,
    'rho_c': 1.30e3,
    'term_threshold': 1e-5,
    't_max2': 3600,
    'rtol': 1e-5,
    'atol': 1e-8
}

class PhysicalModel:
    # 模型实现同之前，省略...
    def __init__(self, T, H, SC, params):
        self.T = T + 273.15
        self.H = H
        self.SC = SC
        self.params = params
        self.mc0 = SC * 0.01 * 3e-2
        (self.k1, self.kh, self.N0, self.kz, self.kv, self.k_grow, 
         self.kp, self.kn, self.a1, self.b1, self.c1, self.a2, 
         self.b2, self.c2, self.nita, self.E_nita) = params
    
    # 其余方法同之前实现...
    def _calc_volumes(self, mDMF_t, mc_out_val, ms_out):
        VDMF = mDMF_t / PHYS_CONST['rho_DMF']
        V_S = (PHYS_CONST['ms0'] - ms_out) / PHYS_CONST['rho_s']
        Vc = (self.mc0 - mc_out_val) / PHYS_CONST['rho_c']
        V_sol = Vc + V_S + VDMF
        return Vc, VDMF, V_sol
    
    def _vvap_(self, mDMF_t, ms_out, mc_out):
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out, ms_out)
        if V_sol < 1e-12:
            return 0.0
        P_sat = 10 ** (6.934 - 1234.731 / (self.T + 216.888))
        return self.k1 * (VDMF / V_sol) * P_sat * (1 - self.kh * 0.01 * self.H)
    
    def Ss(self):
        return self.a1 * self.T **2 + self.b1 * self.T + self.c1
    
    def Sc(self):
        return self.a2 * self.T** 2 + self.b2 * self.T + self.c2
    
    def mc_out(self, mDMF_t):
        return max(0, self.mc0 - mDMF_t * self.Sc())
    
    def ms_out(self, mDMF_t):
        return max(0, PHYS_CONST['ms0'] - mDMF_t * self.Ss())
    
    def r0(self, ms_out_val):
        if self.N0 <= 0 or ms_out_val <= 0:
            return 0.0
        return ((3 * ms_out_val) / (4 * pi * PHYS_CONST['rho_s'] * self.N0)) ** (1/3)
    
    def _D_(self, mc_out_val, ms_out_val, mDMF_t):
        nita_T = self.nita * exp(self.E_nita / (PHYS_CONST['R'] * self.T))
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out_val, ms_out_val)
        if V_sol < 1e-12:
            return 0.0
        fai_c = (mc_out_val / PHYS_CONST['rho_c']) / V_sol
        r0_val = self.r0(ms_out_val)
        if r0_val < 1e-12:
            return 0.0
        return (PHYS_CONST['kB'] * self.T) / (6 * pi * nita_T * (1 + 2.5 * fai_c) * r0_val)
    
    def v_average(self, mc_out_val, ms_out_val, mDMF_t):
        D = self._D_(mc_out_val, ms_out_val, mDMF_t)
        return self.kv * sqrt(max(D, 0.0))
    
    def collision(self, t, mc_out_val, ms_out_val, mDMF_t):
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out_val, ms_out_val)
        r0_val = self.r0(ms_out_val)
        if V_sol < 1e-12 or r0_val < 1e-12:
            return 0.0
        n = (ms_out_val / (PHYS_CONST['rho_s'] * (4/3) * pi * r0_val ** 3 * V_sol)) * exp(-self.kn * t)
        Z = sqrt(2) * n * pi * r0_val ** 2 * self.v_average(mc_out_val, ms_out_val, mDMF_t)
        return self.kz * Z * (4/3) * pi * r0_val ** 3 * PHYS_CONST['rho_s']
    
    def absorb(self, mc_out_val, ms_out_val, mDMF_t, coll_absorb_sum):
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out_val, ms_out_val)
        if V_sol < 1e-12:
            return 0.0
        return self.k_grow * self.v_average(mc_out_val, ms_out_val, mDMF_t) * (ms_out_val / V_sol) * coll_absorb_sum
    
    def termination_event(self, t, y):
        current_vvap = self._vvap_(y[0], self.ms_out(y[0]), self.mc_out(y[0]))
        return current_vvap - PHYS_CONST['term_threshold']
    termination_event.terminal = True
    termination_event.direction = -1
    
    def fly_equation(self, t, y):
        dydt = np.zeros_like(y)
        dydt[0] = -self._vvap_(y[0], self.ms_out(y[0]), self.mc_out(y[0]))
        return dydt
    
    def mDMF_end(self):
        y0 = [PHYS_CONST['mDMF']]
        sol = solve_ivp(
            self.fly_equation,
            (0, PHYS_CONST['t_max2']),
            y0,
            method='RK45',
            rtol=PHYS_CONST['rtol'],
            atol=PHYS_CONST['atol'],
            events=self.termination_event
        )
        return sol.y[0, -1] if sol.success else np.nan
    
    def system_of_equations(self, t, y):
        dydt = np.zeros_like(y)
        ms_out = max(0.0, self.ms_out(self.mDMF_end()) - y[0] - y[1])
        mc_out = max(0.0, self.mc_out(self.mDMF_end()))
        dydt[0] = self.collision(t, mc_out, ms_out, self.mDMF_end())
        dydt[1] = self.absorb(mc_out, ms_out, self.mDMF_end(), y[0] + y[1])
        return dydt


def model(T, H, SC, params):
    phys_model = PhysicalModel(T, H, SC, params)
    y0 = [0.0, 0.0]
    sol = solve_ivp(
        phys_model.system_of_equations,
        (0, PHYS_CONST['t_max2']),
        y0,
        method='RK45',
        rtol=PHYS_CONST['rtol'],
        atol=PHYS_CONST['atol'],
    )
    return phys_model.kp * (sol.y[0, -1] + sol.y[1, -1]) if sol.success else np.nan


# 数据加载
def load_data():
    try:
        excel_file = pd.ExcelFile('C:/Users/ASUS/Desktop/附件2.xlsx')
        df = excel_file.parse('Sheet1')
        df.columns = ['编号', '温度 （°C）', '湿度 (%)', '固含量 (%)', '孔面积占比 (%)']
        df = df[11:].reset_index(drop=True)
        T_data = df['温度 （°C）'].astype(float).values 
        H_data = df['湿度 (%)'].astype(float).values
        SC_data = df['固含量 (%)'].astype(float).values
        target_data = df['孔面积占比 (%)'].astype(float).values
        valid_mask = ~np.isnan(T_data) & ~np.isnan(H_data) & ~np.isnan(SC_data) & ~np.isnan(target_data)
        return (T_data[valid_mask], H_data[valid_mask], 
                SC_data[valid_mask], target_data[valid_mask])
    except Exception as e:
        print(f"数据加载错误: {e}")
        return (np.array([50, 60, 70, 80]), np.array([30, 40, 50, 60]), 
                np.array([10, 15, 20, 25]), np.array([25, 30, 35, 40]))


# 分步估计：按物理意义分组
def stepwise_estimation():
    T_data, H_data, SC_data, target_data = load_data()
    n_samples = len(T_data)
    print(f"数据样本数: {n_samples}，开始分步参数估计...")
    
    # 参数名称和分组（按物理过程）
    param_names = ['k1', 'kh', 'N0', 'kz', 'kv', 'k_grow', 'kp', 'kn', 
                   'a1', 'b1', 'c1', 'a2', 'b2', 'c2', 'nita', 'E_nita']
    
    # 分组定义（按物理过程）
    group1 = [0, 1]          # 蒸发相关参数 (k1, kh)
    group2 = [8, 9, 10, 11, 12, 13]  # 溶解度相关参数 (a1, b1, c1, a2, b2, c2)
    group3 = [2, 7]          # 成核相关参数 (N0, kn)
    group4 = [3, 4, 5, 14, 15]  # 扩散与生长相关 (kz, kv, k_grow, nita, E_nita)
    group5 = [6]             # 比例系数 (kp)
    all_groups = [group1, group2, group3, group4, group5]
    
    # 初始参数猜测值
    params = np.array([
        5e-7, 0.5, 1e12, 0.3, 1e-6, 0.5, 5e4, 1e3,
        1e-4, 0, 0, -1e-4, 0, 0, 8e-4, 8e3
    ])
    
    # 参数上下界
    lower_bounds = np.array([1e-8, 0, 1e10, 0, 1e-8, 0, 1e4, 1e2, 0, -10, -10, -50, -10, -10, 5e-4, 5e3])
    upper_bounds = np.array([1e-5, 1, 1e14, 1, 1e-4, 1, 1e5, 1e5, 1e-3, 100, 30, 0, 30, 30, 1e-3, 1.5e4])
    
    # 残差函数（用于局部优化）
    def residuals局部(param_subset, fixed_params, group_indices, T, H, SC, target):
        full_params = fixed_params.copy()
        full_params[group_indices] = param_subset
        res = []
        for i in range(len(T)):
            pred = model(T[i], H[i], SC[i], full_params)
            res.append(pred - target[i] if not np.isnan(pred) else 1000.0)
        return np.array(res)
    
    # 迭代优化各组参数
    for iter in range(30):  # 迭代3轮，确保各组参数相互适配
        print(f"\n===== 迭代轮次 {iter+1}/3 =====")
        for i, group in enumerate(all_groups):
            group_name = f"组{i+1} ({[param_names[j] for j in group]})"
            print(f"优化{group_name}...")
            
            # 固定其他参数，优化当前组
            fixed_params = params.copy()
            group_lb = lower_bounds[group]
            group_ub = upper_bounds[group]
            initial_subset = params[group]
            
            # 局部优化
            result = least_squares(
                residuals局部,
                initial_subset,
                args=(fixed_params, group, T_data, H_data, SC_data, target_data),
                bounds=(group_lb, group_ub),
                method='trf',
                max_nfev=50
            )
            
            # 更新参数
            params[group] = result.x
            print(f"优化完成，残差平方和: {np.sum(result.fun**2):.6f}")
    
    # 最终评估
    predictions = [model(T_data[i], H_data[i], SC_data[i], params) for i in range(n_samples)]
    predictions = np.array(predictions)
    rmse = np.sqrt(np.mean((predictions - target_data)**2))
    r2 = 1 - np.sum((target_data - predictions)** 2) / np.sum((target_data - np.mean(target_data))**2)
    
    # 输出结果
    print("\n===== 最终参数 =====")
    for name, val in zip(param_names, params):
        print(f"{name}: {val:.6g}")
    
    print(f"\n预测性能: RMSE={rmse:.4f}, R²={r2:.4f}")
    
    # 可视化
    plt.figure(figsize=(10, 6))
    plt.scatter(target_data, predictions, c='green', alpha=0.7)
    plt.plot([target_data.min(), target_data.max()], 
             [target_data.min(), target_data.max()], 'r--')
    plt.xlabel('实际孔面积占比 (%)')
    plt.ylabel('预测孔面积占比 (%)')
    plt.title(f'分步估计预测结果 (R²={r2:.4f})')
    plt.grid(True)
    plt.show()
    
    return params


if __name__ == "__main__":
    best_params = stepwise_estimation()
    