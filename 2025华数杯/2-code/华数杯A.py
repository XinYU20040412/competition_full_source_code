# -*- coding: utf-8 -*-
"""
Created on Fri Aug  8 11:17:57 2025

@author: ASUS
"""
from scipy.optimize import curve_fit
from scipy import stats
from math import sqrt,pi,exp
from scipy.integrate import solve_ivp
import numpy as  np
import pandas as pd
R=8.314
kB=1.38e-23

ms0=6e-3
rho_s=1.26e3#kg/m3

mDMF=24e-3
rho_DMF=0.944e3
rho_c=1.30e3


#蒸发阶段   
def _vvap_(k1,kh,T,H,SC,mDMF_t,ms_out,mc_out):
    mc0=SC*0.01*3e-2
    Vc=(mc0-mc_out)/rho_c
    Vs=ms0/rho_s
    VDMF=mDMF_t/rho_DMF
    V_sol=Vc+Vs+VDMF
    P_sat = 10 **(6.934 - 1234.731/(T + 216.888))  # Antoine方程
    return k1*(VDMF/V_sol)*P_sat*(1-kh*0.01*H)

#%%析出
def Ss(T,a1,b1,c1):
    return a1*T**2+b1*T+c1
def Sc(T,a2,b2,c2):
    return a2*T**2+b2*T+c2
def mc_out(mDMF_t,T,SC,a2,b2,c2):
    mc0=SC*0.01*3e-2
    mc__out = max(0, mc0 - mDMF_t *Sc(T,a2,b2,c2) )# 析出量
    return mc__out
def ms_out(mDMF_t,T,a1,b1,c1):
    ms__out = max(0, ms0 - mDMF_t *Ss(T,a1,b1,c1) )# 析出量
    return ms__out
#%%成孔

def r0(ms_out,N0):
    return((3*ms_out)/(4*pi*rho_s*N0))**(1/3)
def _D_(T,SC,mc_out,ms_out,mDMF_t,nita,E_nita,N0):
    nita_T=nita*exp(E_nita/(R*T))
    mc0=SC*0.01*3e-2
    Vc=(mc0-mc_out)/rho_c
    Vs=ms0/rho_s
    VDMF=mDMF_t/rho_DMF
    V_sol=Vc+Vs+VDMF
    fai_c=(mc_out/rho_c)/V_sol
    return (kB*T)/(6*pi*nita_T(1+2.5*fai_c)*r0(ms_out,N0))
def v_average(kv,T,SC,mc_out,ms_out,mDMF_t,nita,E_nita,N0):
    return kv*sqrt(_D_(T,SC,mc_out,ms_out,mDMF_t,nita,E_nita,N0))
def  collision(t,kv,kz,kn,T,SC,mc_out,ms_out,mDMF_t,nita,E_nita,N0):
    mc0=SC*0.01*3e-2
    Vc=(mc0-mc_out)/rho_c
    Vs=ms0/rho_s
    VDMF=mDMF_t/rho_DMF
    V_sol=Vc+Vs+VDMF
    n=(ms_out/(rho_s*(4/3)*pi*r0(ms_out,N0)**3*V_sol))*exp(-kn*t)
    Z=sqrt(2)*n*pi*r0(ms_out,N0)**2*v_average(kv,T,SC,mc_out,ms_out,mDMF_t,nita,E_nita,N0)
    return kz*Z*(4/3)*pi*r0(ms_out,N0)**3*rho_s
def absorb(k_grow,kv,T,SC,mc_out,ms_out,mDMF_t,nita,E_nita,N0):
    mc0=SC*0.01*3e-2
    Vc=(mc0-mc_out)/rho_c
    Vs=ms0/rho_s
    VDMF=mDMF_t/rho_DMF
    V_sol=Vc+Vs+VDMF
    return k_grow*v_average(kv,T,SC,mc_out,ms_out,mDMF_t,nita,E_nita,N0)*(ms_out/V_sol)
#%%主程序
def model(T,H,SC,params):
    k1,kh,N0,kz,kv,k_grow,kp,kn,a1,b1,c1,a2,b2,c2,nita,E_nita=params
    mc0=SC*0.01*3e-2
    def system_of_equations(t,y):
        dydt=np.zeros_like(y)
        #y0是mDMF_t,y1 is ms_out,y2 is mc_out,y3 is MCOLLISION,Y4is Mabsorb，y5 is the final goal
        dydt[0]=-_vvap_(k1,kh,T,H,SC,y[0],y[1],y[2])
        dydt[1]=max(0,ms0-y[0]*Ss(T,a1,b1,c1)-y[3]-y[4])
        dydt[2]=max(0,mc0-y[0]*Sc(T,a2,b2,c2))
        dydt[3]=collision(t,kv,kz,kn,T,SC,y[2],y[1],y[0],nita,E_nita,N0)
        dydt[4]=absorb(k_grow,kv,T,SC,y[2],y[1],y[0],nita,E_nita,N0)*(y[3]+y[4])
       
        return dydt
    # 定义终止事件：当dydt[0] < 1e-12时触发
    def termination_event(t, y):
        # 计算当前的dydt[0]值
        current_dydt0 = _vvap_(k1, kh, T, H, SC, y[0], y[1], y[2])
        # 当条件满足时返回0，event_detector会检测到这个零点
        return current_dydt0 - 1e-12
    termination_event.terminanl=True
    termination_event.direction=-1
    y0=[24e-3,0,0,0,0]
    t_span=(0,360000,2)
    sol=solve_ivp(system_of_equations, t_span, y0, method='RK45',rtol=1e-6,atol=1e-9, events=termination_event )
    M=kp*(sol.y[3,-1]+sol.y[4,-1])
    return M
#%%
excel_file = pd.ExcelFile('C:/Users/ASUS/Desktop/附件2.xlsx')
# 从第12行(index=11)开始加载数据，设置第11行(index=10)为表头
df = excel_file.parse('Sheet1')
# 手动指定表头
df.columns = ['编号', '温度 （°C）', '湿度 (%)', '固含量 (%)', '孔面积占比 (%)']

# 从第12行(index=11)开始加载数据
df = df[11:]

# 重置索引
df = df.reset_index(drop=True)

# 提取自变量和因变量数据
T_data = df['温度 （°C）'].values+273.15
H_data = df['湿度 (%)'].values
SC_data = df['固含量 (%)'].values
target_data = df['孔面积占比 (%)'].values

# 带边界的初始猜测（符合物理意义）
initial_guess = [
    5e-7, 0.5, 1e12, 0.3, 1e-6, 0.5, 5e4, 1e3,  # 蒸发/碰撞参数
    1e-4, 0, 0, -1e-4, 0, 0, 8e-4, 8e3          # 溶解度/粘度参数
]
bounds = (
    # 下限
    [1e-8, 0, 1e10, 0, 1e-8, 0, 1e4, 1e2,    # k1, kh, N0, kz, kv, k_grow, kp, kn
     0, -np.inf, -np.inf, -1e-3, -np.inf, -np.inf, 5e-4, 5e3],  # a1≥0, a2≤0, nita≥0.5e-3
    # 上限
    [1e-5, 1, 1e14, 1, 1e-4, 1, 1e5, 1e5,    # 参数上限
     1e-3, np.inf, np.inf, 0, np.inf, np.inf, 1e-3, 1.5e4]
)
        

from lmfit import minimize,Parameters,report_fit
        
def objective(params, T, H, SC, target):
    """LMFit目标函数：计算残差"""
    args = (T, H, SC)
    model_pred = model([
        params['k1'].value, params['kh'].value, params['N0'].value,
        params['kz'].value, params['kv'].value, params['k_grow'].value,
        params['kp'].value, params['kn'].value,
        params['a1'].value, params['b1'].value, params['c1'].value,
        params['a2'].value, params['b2'].value, params['c2'].value,
        params['nita'].value, params['E_nita'].value
    ], *args)
    return (model_pred - target)  # 返回残差数组

# 配置参数对象（带边界和约束）
fit_params = Parameters()
fit_params.add('k1', value=5e-7, min=1e-8, max=1e-5, vary=True)
fit_params.add('kh', value=0.5, min=0, max=1, vary=True)
fit_params.add('N0', value=1e12, min=1e10, max=1e14, vary=True)
fit_params.add('kz', value=0.3, min=0, max=1, vary=True)
fit_params.add('kv', value=1e-6, min=1e-8, max=1e-4, vary=True)
fit_params.add('k_grow', value=0.5, min=0, max=1, vary=True)
fit_params.add('kp', value=5e4, min=1e4, max=1e5, vary=True)
fit_params.add('kn', value=1e3, min=1e2, max=1e5, vary=True)
fit_params.add('a1', value=1e-4, min=0, max=1e-3, vary=True)  # 环丁砜溶解度随T增加
fit_params.add('b1', value=0, vary=True)
fit_params.add('c1', value=0, vary=True)
fit_params.add('a2', value=-1e-4, max=0, vary=True)  # 纤维素溶解度随T降低
fit_params.add('b2', value=0, vary=True)
fit_params.add('c2', value=0, vary=True)
fit_params.add('nita', value=8e-4, min=5e-4, max=1e-3, vary=True)  # DMF粘度（摘要2）
fit_params.add('E_nita', value=8e3, min=5e3, max=1.5e4, vary=True)
# 执行拟合
result = minimize(
    objective, fit_params, 
    args=(T_data, H_data, SC_data, target_data),
    method='least_squares',  # 推荐使用信赖域算法
    max_nfev=10000
)

# 输出结果
report_fit(result)
print("最优孔面积占比预测值：", model(result.params.valuesdict(), T_data, H_data, SC_data))
  
                                                                          


    
    
    