# -*- coding: utf-8 -*-
"""
Created on Sat Aug  9 11:59:54 2025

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
#%%

# 蒸发阶段
def _vvap_(k1, kh, T, H, SC, mDMF_t, ms_out, mc_out):
    mc0 = SC * 0.01 * 3e-2
    Vc = (mc0 - mc_out) / rho_c
    Vs = ms0 / rho_s
    VDMF = mDMF_t / rho_DMF
    V_sol = Vc + Vs + VDMF
    P_sat = 10 ** (6.934 - 1234.731 / (T + 216.888))  # Antoine方程
    return k1 * (VDMF / V_sol) * P_sat * (1 - kh * 0.01 * H)


# 析出过程
def Ss(T, a1, b1, c1):
    return a1 * T ** 2 + b1 * T + c1

def Sc(T, a2, b2, c2):
    return a2 * T ** 2 + b2 * T + c2

def mc_out(mDMF_t, T, SC, a2, b2, c2):
    mc0 = SC * 0.01 * 3e-2
    mc__out = max(0, mc0 - mDMF_t * Sc(T, a2, b2, c2))  # 析出量
    return mc__out

def ms_out(mDMF_t, T, a1, b1, c1):
    ms__out = max(0, ms0 - mDMF_t * Ss(T, a1, b1, c1))  # 析出量
    return ms__out

#%%
# 成孔过程
def r0(ms_out_val, N0):
    if N0 <= 0 or ms_out_val <= 0:
        return 0
    return ((3 * ms_out_val) / (4 * pi * rho_s * N0)) ** (1/3)

def _D_(T, SC, mc_out_val, ms_out_val, mDMF_t, nita, E_nita, N0):
    nita_T = nita * exp(E_nita / (R * T))
    mc0 = SC * 0.01 * 3e-2
    Vc = (mc0 - mc_out_val) / rho_c
    Vs = ms0 / rho_s
    VDMF = mDMF_t / rho_DMF
    V_sol = Vc + Vs + VDMF
    fai_c = (mc_out_val / rho_c) / V_sol if V_sol != 0 else 0
    # 修正：将nita_T(...)改为nita_T*(...)
    return (kB * T) / (6 * pi * nita_T * (1 + 2.5 * fai_c) * r0(ms_out_val, N0))

def v_average(kv, T, SC, mc_out_val, ms_out_val, mDMF_t, nita, E_nita, N0):
    D = _D_(T, SC, mc_out_val, ms_out_val, mDMF_t, nita, E_nita, N0)
    return kv * sqrt(max(D, 0))  # 确保根号内非负

def collision(t, kv, kz, kn, T, SC, mc_out_val, ms_out_val, mDMF_t, nita, E_nita, N0):
    mc0 = SC * 0.01 * 3e-2
    Vc = (mc0 - mc_out_val) / rho_c
    Vs = ms0 / rho_s
    VDMF = mDMF_t / rho_DMF
    V_sol = Vc + Vs + VDMF
    
    r0_val = r0(ms_out_val, N0)
    if V_sol == 0 or r0_val == 0:
        return 0
        
    n = (ms_out_val / (rho_s * (4/3) * pi * r0_val ** 3 * V_sol)) * exp(-kn * t)
    Z = sqrt(2) * n * pi * r0_val ** 2 * v_average(kv, T, SC, mc_out_val, ms_out_val, mDMF_t, nita, E_nita, N0)
    return kz * Z * (4/3) * pi * r0_val ** 3 * rho_s

def absorb(k_grow, kv, T, SC, mc_out_val, ms_out_val, mDMF_t, nita, E_nita, N0):
    mc0 = SC * 0.01 * 3e-2
    Vc = (mc0 - mc_out_val) / rho_c
    Vs = ms0 / rho_s
    VDMF = mDMF_t / rho_DMF
    V_sol = Vc + Vs + VDMF
    
    if V_sol == 0:
        return 0
        
    return k_grow * v_average(kv, T, SC, mc_out_val, ms_out_val, mDMF_t, nita, E_nita, N0) * (ms_out_val / V_sol)
#%%%

# 主程序
def model(T, H, SC, params):
    # 解析参数
    k1, kh, N0, kz, kv, k_grow, kp, kn, a1, b1, c1, a2, b2, c2, nita, E_nita = params
    mc0 = SC * 0.01 * 3e-2
    
    def system_of_equations(t, y):
        dydt = np.zeros_like(y)
        # y0: mDMF_t, y1: ms_out, y2: mc_out, y3: MCOLLISION, y4: Mabsorb
        ms_out = max(0, ms0 - y[0] * Ss(T, a1, b1, c1) - y[3] - y[4])
        mc_out = max(0, mc0 - y[0] * Sc(T, a2, b2, c2))
        dydt[0] = -_vvap_(k1, kh, T, H, SC, y[0],  ms_out, mc_out)
        
        dydt[1] = collision(t, kv, kz, kn, T, SC, mc_out, ms_out, y[0], nita, E_nita, N0)
        dydt[2] = absorb(k_grow, kv, T, SC, mc_out,  ms_out, y[0], nita, E_nita, N0) * (y[1] + y[2])
        return dydt
    
    # 定义终止事件：当dydt[0] < 1e-12时触发
    def termination_event(t, y):
        current_dydt0 = _vvap_(k1, kh, T, H, SC, y[0], y[1], y[2])
        return current_dydt0 - 1e-5  # 当条件满足时返回0                                         ##################################
    
    # 修正拼写错误：terminanl -> terminal
    termination_event.terminal = True
    termination_event.direction = -1  # 只检测从上方穿过阈值
    
    y0 = [24e-3, 0, 0, 0, 0]
    # 修正t_span格式：solve_ivp的t_span只需要开始和结束，不需要步长
    t_span = (0, 36000) ############################################################################################
    sol = solve_ivp(
        system_of_equations, 
        t_span, 
        y0, 
        method='RK45' ,          ##################################################################################
        rtol=1e-5,
        atol=1e-8,
        events=termination_event
    )
    
    # 检查求解是否成功
    if not sol.success:
        print(f"求解失败: {sol.message}")
        return np.nan
        
    # 计算最终孔面积占比
    M = kp * (sol.y[3, -1] + sol.y[4, -1])
    return M


# 读取和处理数据
try:
    # 读取Excel文件
    excel_file = pd.ExcelFile('C:/Users/ASUS/Desktop/附件2.xlsx')
    df = excel_file.parse('Sheet1')
    
    # 数据预处理
    df.columns = ['编号', '温度 （°C）', '湿度 (%)', '固含量 (%)', '孔面积占比 (%)']
    df = df[11:].reset_index(drop=True)  # 从第12行开始取数据
    
    # 提取数据并转换温度为开尔文
    T_data = df['温度 （°C）'].astype(float).values + 273.15
    H_data = df['湿度 (%)'].astype(float).values
    SC_data = df['固含量 (%)'].astype(float).values
    target_data = df['孔面积占比 (%)'].astype(float).values

  
    # 定义目标函数
    def objective(params, T, H, SC, target):
        #计算残差
        # 将参数转换为列表
        param_list = [
            params['k1'].value, params['kh'].value, params['N0'].value,
            params['kz'].value, params['kv'].value, params['k_grow'].value,
            params['kp'].value, params['kn'].value,
            params['a1'].value, params['b1'].value, params['c1'].value,
            params['a2'].value, params['b2'].value, params['c2'].value,
            params['nita'].value, params['E_nita'].value
        ]
        
        # 计算每个数据点的残差
        residuals = []
        for t, h, sc, tar in zip(T, H, SC, target):
            pred = model(t, h, sc, param_list)
            residuals.append(pred - tar)
        
        return np.array(residuals)

    # 设置拟合参数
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
        max_nfev=30000
    )

    # 输出拟合结果
    report_fit(result)
    
    # 计算并打印预测值
    best_params = [
        result.params['k1'].value, result.params['kh'].value, result.params['N0'].value,
        result.params['kz'].value, result.params['kv'].value, result.params['k_grow'].value,
        result.params['kp'].value, result.params['kn'].value,
        result.params['a1'].value, result.params['b1'].value, result.params['c1'].value,
        result.params['a2'].value, result.params['b2'].value, result.params['c2'].value,
        result.params['nita'].value, result.params['E_nita'].value
    ]
    
    predictions = [model(t, h, sc, best_params) for t, h, sc in zip(T_data, H_data, SC_data)]
    print("\n最优孔面积占比预测值：", predictions)
    
    # 计算R²值评估拟合效果
    ss_total = np.sum((target_data - np.mean(target_data)) ** 2)
    ss_residual = np.sum(result.residual ** 2)
    r_squared = 1 - (ss_residual / ss_total)
    print(f"\n拟合优度 R²: {r_squared:.4f}")

except Exception as e:
    print(f"执行过程中出错: {str(e)}")
