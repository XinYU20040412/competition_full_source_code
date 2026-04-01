# -*- coding: utf-8 -*-
"""
Created on Sat Aug  9 16:09:53 2025

@author: ASUS
"""

from scipy.optimize import curve_fit
from scipy import stats
from math import sqrt, pi, exp
from scipy.integrate import solve_ivp
import numpy as np
import pandas as pd
from lmfit import minimize, Parameters, report_fit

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
    't_max': 36000,          # 最大积分时间
    'rtol': 1e-5,            # 相对容差
    'atol': 1e-8             # 绝对容差
}

class PhysicalModel:
    """物理模型封装类，减少重复计算并优化参数管理"""
    
    def __init__(self, T, H, SC, params):
        # 初始化参数，一次计算多次使用
        self.T = T
        self.H = H
        self.SC = SC
        self.params = params
        self.mc0 = SC * 0.01 * 3e-2  # 预计算常数
        
        # 解析参数并存储为实例变量，减少属性查找开销
        (self.k1, self.kh, self.N0, self.kz, self.kv, self.k_grow, 
         self.kp, self.kn, self.a1, self.b1, self.c1, self.a2, 
         self.b2, self.c2, self.nita, self.E_nita) = params
        
        # 预计算常数值
        self.Vs = PHYS_CONST['ms0'] / PHYS_CONST['rho_s']
        
    def _calc_volumes(self, mDMF_t, mc_out_val):
        """计算体积相关参数，避免重复计算"""
        VDMF = mDMF_t / PHYS_CONST['rho_DMF']
        Vc = (self.mc0 - mc_out_val) / PHYS_CONST['rho_c']
        V_sol = Vc + self.Vs + VDMF
        return Vc, VDMF, V_sol
    
    # 蒸发阶段
    def _vvap_(self, mDMF_t, ms_out, mc_out):
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out)
        if V_sol == 0:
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
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out_val)
        if V_sol == 0:
            return 0.0
            
        # 体积分数计算
        fai_c = (mc_out_val / PHYS_CONST['rho_c']) / V_sol
        
        # 扩散系数计算
        r0_val = self.r0(ms_out_val)
        if r0_val == 0:
            return 0.0
            
        return (PHYS_CONST['kB'] * self.T) / (6 * pi * nita_T * (1 + 2.5 * fai_c) * r0_val)
    
    def v_average(self, mc_out_val, ms_out_val, mDMF_t):
        """平均速度计算"""
        D = self._D_(mc_out_val, ms_out_val, mDMF_t)
        return self.kv * sqrt(max(D, 0.0))  # 确保根号内非负
    
    def collision(self, t, mc_out_val, ms_out_val, mDMF_t):
        """碰撞过程计算"""
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out_val)
        r0_val = self.r0(ms_out_val)
        
        if V_sol == 0 or r0_val == 0:
            return 0.0
            
        # 颗粒数密度计算
        n = (ms_out_val / (PHYS_CONST['rho_s'] * (4/3) * pi * r0_val ** 3 * V_sol)) * exp(-self.kn * t)
        
        # 碰撞频率计算
        Z = sqrt(2) * n * pi * r0_val ** 2 * self.v_average(mc_out_val, ms_out_val, mDMF_t)
        
        return self.kz * Z * (4/3) * pi * r0_val ** 3 * PHYS_CONST['rho_s']
    
    def absorb(self, mc_out_val, ms_out_val, mDMF_t, coll_absorb_sum):
        """吸收过程计算"""
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out_val)
        if V_sol == 0:
            return 0.0
            
        return self.k_grow * self.v_average(mc_out_val, ms_out_val, mDMF_t) * (ms_out_val / V_sol) * coll_absorb_sum
    
    def system_of_equations(self, t, y):
        """微分方程组定义"""
        dydt = np.zeros_like(y)
        # y0: mDMF_t, y1: ms_out, y2: mc_out, y3: MCOLLISION, y4: Mabsorb
        # 计算析出量
        ms_out= max(0.0, self.ms_out(y[0]) - y[1] - y[2])
        mc_out = max(0.0, self.mc_out(y[0]))
        # 计算蒸发速率
        dydt[0] = -self._vvap_(y[0],  ms_out, mc_out)
        # 计算碰撞和吸收
        dydt[1] = self.collision(t, mc_out, ms_out, y[0])
        dydt[2] = self.absorb(mc_out,  ms_out, y[0], y[1] + y[2])
        
        return dydt
    
    def termination_event(self, t, y):
        """终止条件检查"""
        current_vvap = self._vvap_(y[0], y[1], y[2])
        return current_vvap - PHYS_CONST['term_threshold']
    termination_event.terminal = True
    termination_event.direction = -1  # 只检测从上方穿过阈值


def model(T, H, SC, params):
    """主模型函数"""
    # 创建模型实例
    phys_model = PhysicalModel(T, H, SC, params)
    
    # 初始条件
    y0 = [PHYS_CONST['mDMF'], 0.0, 0.0, 0.0, 0.0]
    
    # 求解微分方程
    sol = solve_ivp(
        phys_model.system_of_equations,
        (0, PHYS_CONST['t_max']),
        y0,
        method='RK45',
        rtol=PHYS_CONST['rtol'],
        atol=PHYS_CONST['atol'],
        events=phys_model.termination_event
    )
    
    # 检查求解是否成功
    if not sol.success:
        print(f"求解失败: {sol.message}")
        return np.nan
        
    # 计算最终孔面积占比
    M = phys_model.kp * (sol.y[3, -1] + sol.y[4, -1])
    return M
#%%
