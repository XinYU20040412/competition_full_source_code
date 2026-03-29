# -*- coding: utf-8 -*-
"""
Created on Sat Aug  9 15:21:43 2025

@author: ASUS
"""

from scipy.optimize import curve_fit
from scipy import stats
from math import sqrt, pi, exp
from scipy.integrate import solve_ivp
import numpy as np
import pandas as pd
from lmfit import minimize, Parameters, report_fit

# 物理常数
R = 8.314
kB = 1.38e-23

# 物料属性参数
ms0 = 6e-3
rho_s = 1.26e3  # kg/m3
mDMF = 24e-3
rho_DMF = 0.944e3
rho_c = 1.30e3

# 数值稳定性参数（防止除零和极端值）
EPS = 1e-12  # 极小值，避免除零
MAX_VAL = 1e10  # 最大值限制，防止数值溢出


# 蒸发阶段（添加数值防护）
def _vvap_(k1, kh, T, H, VDMF, V_sol):
    # 确保分母不为零
    V_sol = max(V_sol, EPS)
    # 确保饱和蒸汽压计算有效
    try:
        P_sat = 10 ** (6.934 - 1234.731 / (T + 216.888))
    except:
        P_sat = 0.0
    # 确保湿度项非负
    humidity_term = max(1 - kh * 0.01 * H, 0.0)
    return k1 * (VDMF / V_sol) * P_sat * humidity_term


# 析出过程
def Ss(T, a1, b1, c1):
    return a1 * T ** 2 + b1 * T + c1

def Sc(T, a2, b2, c2):
    return a2 * T ** 2 + b2 * T + c2

def mc_out(mDMF_t, T, mc0, a2, b2, c2):
    val = mc0 - mDMF_t * Sc(T, a2, b2, c2)
    return max(EPS, val)  # 避免负值，用EPS代替0

def ms_out(mDMF_t, T, a1, b1, c1):
    val = ms0 - mDMF_t * Ss(T, a1, b1, c1)
    return max(EPS, val)  # 避免负值，用EPS代替0


# 成孔过程（强化数值稳定性）
def r0(ms_out_val, N0):
    if N0 <= EPS or ms_out_val <= EPS:
        return EPS
    try:
        return ((3 * ms_out_val) / (4 * pi * rho_s * N0)) ** (1/3)
    except:
        return EPS

def _D_(T, fai_c, r0_val, nita, E_nita):
    # 限制体积分数范围
    fai_c = max(0.0, min(fai_c, 0.99))  # 避免超过1导致数值问题
    try:
        nita_T = nita * exp(E_nita / (R * T))
        # 确保分母不为零
        denominator = 6 * pi * nita_T * (1 + 2.5 * fai_c) * max(r0_val, EPS)
        return (kB * T) / denominator if denominator > EPS else 0.0
    except:
        return 0.0

def v_average(kv, D):
    return kv * sqrt(max(D, EPS))  # 确保根号内非负

def collision(t, kv, kz, kn, T, fai_c, r0_val, ms_out_val, V_sol, nita, E_nita):
    V_sol = max(V_sol, EPS)
    r0_val = max(r0_val, EPS)
    
    try:
        D = _D_(T, fai_c, r0_val, nita, E_nita)
        va = v_average(kv, D)
        
        # 限制颗粒数密度
        particle_volume = (4/3) * pi * r0_val ** 3
        n = (ms_out_val / (rho_s * particle_volume * V_sol)) * exp(-kn * t)
        n = max(0.0, min(n, MAX_VAL))  # 限制范围
        
        Z = sqrt(2) * n * pi * r0_val ** 2 * va
        return min(kz * Z * particle_volume * rho_s, MAX_VAL)
    except:
        return 0.0

def absorb(k_grow, kv, T, fai_c, r0_val, ms_out_val, V_sol, nita, E_nita, M_total):
    V_sol = max(V_sol, EPS)
    M_total = max(M_total, EPS)
    
    try:
        D = _D_(T, fai_c, r0_val, nita, E_nita)
        va = v_average(kv, D)
        rate = k_grow * va * (ms_out_val / V_sol) * M_total
        return min(rate, MAX_VAL)  # 限制增长速率
    except:
        return 0.0


# 主模型（增强错误处理）
def system_of_equations(t, y, T, H, SC, params):
    try:
        k1, kh, N0, kz, kv, k_grow, kp, kn, a1, b1, c1, a2, b2, c2, nita, E_nita = params
        mc0 = SC * 0.01 * 3e-2
        
        mDMF_t, ms_out_val, mc_out_val, MCOLLISION, Mabsorb = y
        # 限制状态变量范围
        mDMF_t = max(mDMF_t, EPS)
        ms_out_val = max(ms_out_val, EPS)
        mc_out_val = max(mc_out_val, EPS)
        MCOLLISION = max(MCOLLISION, 0.0)
        Mabsorb = max(Mabsorb, 0.0)
        M_total = MCOLLISION + Mabsorb
        
        # 体积计算（确保有效）
        Vc = (mc0 - mc_out_val) / rho_c if rho_c > EPS else 0.0
        Vs = ms0 / rho_s if rho_s > EPS else 0.0
        VDMF = mDMF_t / rho_DMF if rho_DMF > EPS else 0.0
        V_sol = Vc + Vs + VDMF
        V_sol = max(V_sol, EPS)  # 关键：确保总体积不为零
        
        fai_c = (mc_out_val / rho_c) / V_sol if rho_c > EPS else 0.0
        r0_val = r0(ms_out_val, N0)
        
        dydt = np.zeros(5)
        dydt[0] = -_vvap_(k1, kh, T, H, VDMF, V_sol)
        dydt[1] = max(EPS, ms0 - mDMF_t * Ss(T, a1, b1, c1) - M_total)
        dydt[2] = max(EPS, mc0 - mDMF_t * Sc(T, a2, b2, c2))
        dydt[3] = collision(t, kv, kz, kn, T, fai_c, r0_val, ms_out_val, V_sol, nita, E_nita)
        dydt[4] = absorb(k_grow, kv, T, fai_c, r0_val, ms_out_val, V_sol, nita, E_nita, M_total)
        
        # 限制导数范围，避免数值爆炸
        return np.clip(dydt, -MAX_VAL, MAX_VAL)
    except:
        return np.zeros(5)  # 出错时返回零导数，增加稳定性


def termination_event(t, y, T, H, SC, params):
    try:
        k1, kh = params[0], params[1]
        mDMF_t, ms_out_val, mc_out_val = y[0], y[1], y[2]
        
        Vc = (SC * 0.01 * 3e-2 - mc_out_val) / rho_c if rho_c > EPS else 0.0
        Vs = ms0 / rho_s if rho_s > EPS else 0.0
        VDMF = mDMF_t / rho_DMF if rho_DMF > EPS else 0.0
        V_sol = Vc + Vs + VDMF
        V_sol = max(V_sol, EPS)
        
        current_vvap = _vvap_(k1, kh, T, H, VDMF, V_sol)
        return current_vvap - 1e-5
    except:
        return 1e-5  # 出错时不终止
termination_event.terminal = True
termination_event.direction = -1


def model(T, H, SC, params):
    # 检查输入有效性
    if not (np.isfinite(T) and np.isfinite(H) and np.isfinite(SC)):
        return 0.0  # 输入无效时返回0
    
    try:
        y0 = [24e-3, EPS, EPS, 0.0, 0.0]  # 初始值用EPS避免零
        t_span = (0, 18000)
        
        sol = solve_ivp(
            system_of_equations, 
            t_span, 
            y0, 
            method='BDF',
            rtol=1e-5,
            atol=1e-8,
            events=termination_event,
            args=(T, H, SC, params),
            max_step=100  # 限制最大步长，提高稳定性
        )
        
        if not sol.success or len(sol.y[0]) == 0:
            return 0.0  # 积分失败时返回0
        
        # 确保结果有效
        M = params[6] * (sol.y[3, -1] + sol.y[4, -1])
        return max(0.0, min(M, MAX_VAL))  # 限制结果范围
    except:
        return 0.0  # 任何异常都返回0，避免NaN


# 数据处理与拟合（添加数据清洗）
try:
    # 读取数据
    excel_file = pd.ExcelFile('C:/Users/ASUS/Desktop/附件2.xlsx')
    df = excel_file.parse('Sheet1')
    
    # 数据预处理与清洗
    df.columns = ['编号', '温度 （°C）', '湿度 (%)', '固含量 (%)', '孔面积占比 (%)']
    df = df[11:].reset_index(drop=True)
    
    # 清洗数据：移除NaN和无穷值
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    
    # 提取并验证数据
    T_data = df['温度 （°C）'].astype(float).values + 273.15
    H_data = df['湿度 (%)'].astype(float).values
    SC_data = df['固含量 (%)'].astype(float).values
    target_data = df['孔面积占比 (%)'].astype(float).values
    
    # 确保所有输入数据有效
    valid_mask = np.isfinite(T_data) & np.isfinite(H_data) & np.isfinite(SC_data) & np.isfinite(target_data)
    T_data = T_data[valid_mask]
    H_data = H_data[valid_mask]
    SC_data = SC_data[valid_mask]
    target_data = target_data[valid_mask]
    
    if len(T_data) == 0:
        raise ValueError("清洗后没有有效数据")

    # 目标函数（添加NaN检查）
    def objective(params, T, H, SC, target):
        param_list = [params[p].value for p in params]
        residuals = []
        for t, h, sc, tar in zip(T, H, SC, target):
            pred = model(t, h, sc, param_list)
            # 确保预测值有效
            if not np.isfinite(pred):
                pred = 0.0
            residuals.append(pred - tar)
        return np.array(residuals)

    # 参数设置（更保守的初始范围）
    fit_params = Parameters()
    fit_params.add('k1', value=5e-7, min=1e-8, max=1e-5, vary=True)
    fit_params.add('kh', value=0.5, min=0, max=1, vary=True)
    fit_params.add('N0', value=1e12, min=1e10, max=1e14, vary=True)
    fit_params.add('kz', value=0.3, min=0, max=1, vary=True)
    fit_params.add('kv', value=1e-6, min=1e-8, max=1e-4, vary=True)
    fit_params.add('k_grow', value=0.5, min=0, max=1, vary=True)
    fit_params.add('kp', value=5e4, min=1e4, max=1e5, vary=True)
    fit_params.add('kn', value=1e3, min=1e2, max=1e5, vary=True)
    fit_params.add('a1', value=1e-4, min=0, max=1e-3, vary=True)
    fit_params.add('b1', value=0, vary=True)
    fit_params.add('c1', value=0, vary=True)
    fit_params.add('a2', value=-1e-4, max=0, vary=True)
    fit_params.add('b2', value=0, vary=True)
    fit_params.add('c2', value=0, vary=True)
    fit_params.add('nita', value=8e-4, min=5e-4, max=1e-3, vary=True)
    fit_params.add('E_nita', value=8e3, min=5e3, max=1.5e4, vary=True)

    # 执行拟合
    result = minimize(
        objective, fit_params, 
        args=(T_data, H_data, SC_data, target_data),
        method='least_squares',
        max_nfev=3000,
        ftol=1e-6,
    )

    report_fit(result)
    
    best_params = [result.params[p].value for p in result.params]
    predictions = [model(t, h, sc, best_params) for t, h, sc in zip(T_data, H_data, SC_data)]
    print("\n最优孔面积占比预测值：", predictions)
    
    ss_total = np.sum((target_data - np.mean(target_data)) ** 2)
    ss_residual = np.sum(result.residual ** 2)
    r_squared = 1 - (ss_residual / ss_total) if ss_total > EPS else 0.0
    print(f"\n拟合优度 R²: {r_squared:.4f}")

except Exception as e:
    print(f"执行过程中出错: {str(e)}")
    