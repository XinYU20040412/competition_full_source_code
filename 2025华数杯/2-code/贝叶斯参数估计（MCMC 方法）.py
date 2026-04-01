# -*- coding: utf-8 -*-
"""
Created on Sun Aug 10 09:37:27 2025

@author: ASUS
"""

import numpy as np
import pandas as pd
import pymc3 as pm
import arviz as az
import theano.tensor as tt
from scipy.integrate import solve_ivp
from math import sqrt, pi, exp
import matplotlib.pyplot as plt
import seaborn as sns
import time

# 设置中文字体
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
sns.set(font_scale=1.2)

# 物理常数（同模型）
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


# 定义模型计算函数（适配Theano张量）
def model_for_mcmc(T, H, SC, params):
    """用于MCMC的模型计算函数，返回预测值"""
    k1, kh, N0, kz, kv, k_grow, kp, kn, a1, b1, c1, a2, b2, c2, nita, E_nita = params
    T_k = T + 273.15  # 转换为开尔文
    mc0 = SC * 0.01 * 3e-2
    
    # 计算mDMF_end
    def fly_equation(t, y):
        mDMF_t = y[0]
        Ss_val = a1 * T_k**2 + b1 * T_k + c1
        Sc_val = a2 * T_k**2 + b2 * T_k + c2
        ms_out_val = max(0.0, PHYS_CONST['ms0'] - mDMF_t * Ss_val)
        mc_out_val = max(0.0, mc0 - mDMF_t * Sc_val)
        
        VDMF = mDMF_t / PHYS_CONST['rho_DMF']
        V_S = (PHYS_CONST['ms0'] - ms_out_val) / PHYS_CONST['rho_s']
        Vc = (mc0 - mc_out_val) / PHYS_CONST['rho_c']
        V_sol = Vc + V_S + VDMF
        
        if V_sol < 1e-12:
            return [0.0]
        P_sat = 10 ** (6.934 - 1234.731 / (T_k + 216.888))
        vvap = k1 * (VDMF / V_sol) * P_sat * (1 - kh * 0.01 * H)
        return [-vvap]
    
    # 求解DMF蒸发
    y0 = [PHYS_CONST['mDMF']]
    sol_dmf = solve_ivp(
        fly_equation, (0, PHYS_CONST['t_max2']), y0,
        method='RK45', rtol=PHYS_CONST['rtol'], atol=PHYS_CONST['atol']
    )
    mDMF_end_val = sol_dmf.y[0, -1] if sol_dmf.success else PHYS_CONST['mDMF']
    
    # 计算成孔过程
    Ss_val = a1 * T_k**2 + b1 * T_k + c1
    Sc_val = a2 * T_k**2 + b2 * T_k + c2
    ms_out_total = max(0.0, PHYS_CONST['ms0'] - mDMF_end_val * Ss_val)
    mc_out_val = max(0.0, mc0 - mDMF_end_val * Sc_val)
    
    # 求解成孔微分方程
    def system_eq(t, y):
        coll, absorb = y
        ms_out = max(0.0, ms_out_total - coll - absorb)
        
        # 体积计算
        VDMF = mDMF_end_val / PHYS_CONST['rho_DMF']
        V_S = (PHYS_CONST['ms0'] - ms_out) / PHYS_CONST['rho_s']
        Vc = (mc0 - mc_out_val) / PHYS_CONST['rho_c']
        V_sol = Vc + V_S + VDMF
        
        if V_sol < 1e-12:
            return [0.0, 0.0]
        
        # 碰撞项计算
        r0_val = ((3 * ms_out) / (4 * pi * PHYS_CONST['rho_s'] * N0)) ** (1/3) if (N0 > 0 and ms_out > 0) else 0.0
        if r0_val < 1e-12:
            collision_val = 0.0
        else:
            n = (ms_out / (PHYS_CONST['rho_s'] * (4/3) * pi * r0_val**3 * V_sol)) * np.exp(-kn * t)
            nita_T = nita * np.exp(E_nita / (PHYS_CONST['R'] * T_k))
            fai_c = (mc_out_val / PHYS_CONST['rho_c']) / V_sol
            D = (PHYS_CONST['kB'] * T_k) / (6 * pi * nita_T * (1 + 2.5 * fai_c) * r0_val) if r0_val > 0 else 0.0
            v_avg = kv * np.sqrt(max(D, 0.0))
            Z = np.sqrt(2) * n * pi * r0_val**2 * v_avg
            collision_val = kz * Z * (4/3) * pi * r0_val**3 * PHYS_CONST['rho_s']
        
        # 吸收项计算
        absorb_val = k_grow * v_avg * (ms_out / V_sol) * (coll + absorb) if V_sol > 0 else 0.0
        
        return [collision_val, absorb_val]
    
    # 求解成孔方程
    y0 = [0.0, 0.0]
    sol_pore = solve_ivp(
        system_eq, (0, PHYS_CONST['t_max2']), y0,
        method='RK45', rtol=PHYS_CONST['rtol'], atol=PHYS_CONST['atol']
    )
    
    # 计算最终孔面积占比
    if sol_pore.success:
        total = sol_pore.y[0, -1] + sol_pore.y[1, -1]
        return kp * total
    else:
        return np.nan


def bayesian_estimation():
    """贝叶斯MCMC参数估计"""
    T_data, H_data, SC_data, target_data = load_data()
    n_samples = len(T_data)
    print(f"数据样本数: {n_samples}，开始贝叶斯参数估计...")
    
    # 定义模型（PyMC3语法）
    with pm.Model() as model:
        # 1. 定义参数先验分布（根据物理意义设定）
        k1 = pm.LogNormal('k1', mu=np.log(5e-7), sigma=1.0)  # 对数正态分布确保正值
        kh = pm.Uniform('kh', lower=0, upper=1)
        N0 = pm.LogNormal('N0', mu=np.log(1e12), sigma=1.5)
        kz = pm.Uniform('kz', lower=0, upper=1)
        kv = pm.LogNormal('kv', mu=np.log(1e-6), sigma=1.0)
        k_grow = pm.Uniform('k_grow', lower=0, upper=1)
        kp = pm.LogNormal('kp', mu=np.log(5e4), sigma=1.0)
        kn = pm.LogNormal('kn', mu=np.log(1e3), sigma=1.5)
        
        a1 = pm.Uniform('a1', lower=0, upper=1e-3)
        b1 = pm.Uniform('b1', lower=-10, upper=100)
        c1 = pm.Uniform('c1', lower=-10, upper=30)
        
        a2 = pm.Uniform('a2', lower=-50, upper=0)
        b2 = pm.Uniform('b2', lower=-10, upper=30)
        c2 = pm.Uniform('c2', lower=-10, upper=30)
        
        nita = pm.Uniform('nita', lower=5e-4, upper=1e-3)
        E_nita = pm.Uniform('E_nita', lower=5e3, upper=1.5e4)
        
        # 2. 打包参数
        params = [k1, kh, N0, kz, kv, k_grow, kp, kn, 
                  a1, b1, c1, a2, b2, c2, nita, E_nita]
        
        # 3. 计算预测值（循环每个数据点）
        predictions = []
        for i in range(n_samples):
            pred = pm.Deterministic(
                f'pred_{i}',
                model_for_mcmc(T_data[i], H_data[i], SC_data[i], params)
            )
            predictions.append(pred)
        
        # 4. 定义似然函数（观测模型）
        sigma = pm.HalfNormal('sigma', sigma=1.0)  # 测量误差
        for i in range(n_samples):
            pm.Normal(
                f'obs_{i}',
                mu=predictions[i],
                sigma=sigma,
                observed=target_data[i]
            )
        
        # 5. MCMC采样
        start_time = time.time()
        trace = pm.sample(
            draws=2000,      # 采样数
            tune=1000,       # 预烧期
            chains=3,        # 3条马尔可夫链
            cores=3,         # 并行核心数
            target_accept=0.95,  # 提高接受率，增强稳定性
            progressbar=True
        )
        
        # 6. 结果分析
        print(f"MCMC采样完成，耗时: {time.time() - start_time:.2f}秒")
        
        # 输出参数后验均值
        print("\n参数后验均值估计:")
        summary = az.summary(trace, round_to=6)
        print(summary[['mean', 'sd', 'hdi_3%', 'hdi_97%']])  # 均值、标准差、94%置信区间
        
        # 可视化参数后验分布
        az.plot_trace(trace, var_names=param_names[:6])  # 展示前6个参数
        plt.tight_layout()
        plt.show()
        
        # 预测值与实际值对比
        pred_mean = np.array([trace[f'pred_{i}'].mean() for i in range(n_samples)])
        rmse = np.sqrt(np.mean((pred_mean - target_data)**2))
        r2 = 1 - np.sum((target_data - pred_mean)** 2) / np.sum((target_data - np.mean(target_data))**2)
        
        plt.figure(figsize=(10, 6))
        plt.scatter(target_data, pred_mean, c='blue', alpha=0.7)
        plt.plot([target_data.min(), target_data.max()], 
                 [target_data.min(), target_data.max()], 'r--')
        plt.xlabel('实际孔面积占比 (%)')
        plt.ylabel('预测孔面积占比 (%)')
        plt.title(f'贝叶斯估计预测结果 (RMSE={rmse:.4f}, R²={r2:.4f})')
        plt.grid(True)
        plt.show()
        
        return trace


# 参数名称
param_names = ['k1', 'kh', 'N0', 'kz', 'kv', 'k_grow', 'kp', 'kn', 
               'a1', 'b1', 'c1', 'a2', 'b2', 'c2', 'nita', 'E_nita']


if __name__ == "__main__":
    # 注意：需要安装pymc3和arviz库（pip install pymc3 arviz）
    trace = bayesian_estimation()
    
    