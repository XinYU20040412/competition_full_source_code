# -*- coding: utf-8 -*-
"""
基于分阶段物理模型的非线性最小二乘参数拟合程序
先求解DMF蒸发过程，再求解碰撞吸收过程
"""

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.integrate import solve_ivp
from math import pi, exp, sqrt
import matplotlib.pyplot as plt
import pandas as pd
from lmfit import minimize as lm_minimize, Parameters, report_fit
import warnings
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings('ignore')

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
    't_max1': 36000,  # 蒸发阶段最大积分时间
    't_max2': 3600,  # 成孔阶段最大积分时间
    'rtol': 1e-5,  # 相对容差
    'atol': 1e-8  # 绝对容差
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

        # 缓存mDMF_end结果，避免重复计算
        self._mDMF_end_cache = None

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
        return self.a1 * T ** 2 + self.b1 * T + self.c1

    def Sc(self):
        """溶解度计算 - Sc"""
        T = self.T
        return self.a2 * T ** 2 + self.b2 * T + self.c2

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
        return ((3 * ms_out_val) / (4 * pi * PHYS_CONST['rho_s'] * self.N0)) ** (1 / 3)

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
        n = (ms_out_val / (PHYS_CONST['rho_s'] * (4 / 3) * pi * r0_val ** 3 * V_sol)) * exp(-self.kn * t)

        # 碰撞频率计算
        Z = sqrt(2) * n * pi * r0_val ** 2 * self.v_average(mc_out_val, ms_out_val, mDMF_t)

        return self.kz * Z * (4 / 3) * pi * r0_val ** 3 * PHYS_CONST['rho_s']

    def absorb(self, mc_out_val, ms_out_val, mDMF_t, coll_absorb_sum):
        """吸收过程计算"""
        Vc, VDMF, V_sol = self._calc_volumes(mDMF_t, mc_out_val)
        if V_sol == 0:
            return 0.0

        return self.k_grow * self.v_average(mc_out_val, ms_out_val, mDMF_t) * (ms_out_val / V_sol) * coll_absorb_sum

    def termination_event(self, t, y):
        """终止条件检查"""
        current_vvap = self._vvap_(y[0], 0, 0)  # 蒸发阶段仅考虑DMF
        return current_vvap - PHYS_CONST['term_threshold']

    termination_event.terminal = True
    termination_event.direction = -1  # 只检测从上方穿过阈值

    def fly_equation(self, t, y):
        """定义微分方程：仅考虑DMF的蒸发过程"""
        dydt = np.zeros_like(y)
        # 这里假设ms_out和mc_out暂时为0，仅计算DMF的蒸发
        dydt[0] = -self._vvap_(y[0], 0, 0)
        return dydt

    def mDMF_end(self):
        """求解DMF蒸发阶段的微分方程，返回蒸发结束时的mDMF值"""
        if self._mDMF_end_cache is not None:
            return self._mDMF_end_cache

        try:
            # 初始条件：仅包含mDMF的初始值
            y0 = [PHYS_CONST['mDMF']]

            # 求解微分方程
            sol = solve_ivp(
                self.fly_equation,
                (0, PHYS_CONST['t_max1']),
                y0,
                method='RK45',
                rtol=PHYS_CONST['rtol'],
                atol=PHYS_CONST['atol'],
                events=self.termination_event
            )

            # 检查求解是否成功
            if not sol.success:
                print(f"DMF蒸发阶段求解失败: {sol.message}")
                self._mDMF_end_cache = np.nan
                return np.nan

            # 缓存并返回最终时刻的mDMF值
            self._mDMF_end_cache = sol.y[0, -1]
            return self._mDMF_end_cache

        except Exception as e:
            print(f"DMF蒸发阶段计算出错: {e}")
            self._mDMF_end_cache = np.nan
            return np.nan

    def system_of_equations(self, t, y):
        """成孔阶段的微分方程组定义"""
        dydt = np.zeros_like(y)
        # y0: MCOLLISION, y1: Mabsorb

        # 获取蒸发结束时的mDMF值
        mDMF_final = self.mDMF_end()
        if np.isnan(mDMF_final):
            return dydt

        # 计算析出量
        ms_out = max(0.0, self.ms_out(mDMF_final) - y[0] - y[1])
        mc_out = max(0.0, self.mc_out(mDMF_final))

        # 计算碰撞和吸收速率
        dydt[0] = self.collision(t, mc_out, ms_out, mDMF_final)
        dydt[1] = self.absorb(mc_out, ms_out, mDMF_final, y[0] + y[1])

        return dydt


def model(T, H, SC, params):
    """分阶段主模型函数"""
    try:
        # 创建模型实例
        phys_model = PhysicalModel(T, H, SC, params)

        # 第一阶段：求解DMF蒸发过程
        mDMF_final = phys_model.mDMF_end()
        if np.isnan(mDMF_final):
            return np.nan

        # 第二阶段：成孔过程初始条件
        y0 = [0.0, 0.0]  # [MCOLLISION, Mabsorb]

        # 求解成孔阶段微分方程
        sol = solve_ivp(
            phys_model.system_of_equations,
            (0, PHYS_CONST['t_max2']),
            y0,
            method='RK45',
            rtol=PHYS_CONST['rtol'],
            atol=PHYS_CONST['atol']
        )

        # 检查求解是否成功
        if not sol.success:
            print(f"成孔阶段求解失败: {sol.message}")
            return np.nan

        # 计算最终孔面积占比
        M = phys_model.kp * (sol.y[0, -1] + sol.y[1, -1])
        return M

    except Exception as e:
        print(f"模型计算出错: {e}")
        return np.nan


class ParameterFitter:
    """参数拟合类 - 支持多种拟合方法"""

    def __init__(self, experimental_data):
        """
        初始化拟合器
        experimental_data: DataFrame，包含列 ['T', 'H', 'SC', 'M_exp']
        """
        self.data = experimental_data
        self.T_data = experimental_data['T'].values
        self.H_data = experimental_data['H'].values
        self.SC_data = experimental_data['SC'].values
        self.M_exp = experimental_data['M_exp'].values

        print(f"加载实验数据: {len(self.M_exp)} 个数据点")
        print(f"温度范围: {self.T_data.min():.1f} - {self.T_data.max():.1f} K")
        print(f"湿度范围: {self.H_data.min():.1f} - {self.H_data.max():.1f} %")
        print(f"浓度范围: {self.SC_data.min():.1f} - {self.SC_data.max():.1f}")
        print(f"M_exp范围: {self.M_exp.min():.4f} - {self.M_exp.max():.4f}")

    def objective_function(self, params):
        """目标函数：计算模型预测值与实验值的残差"""
        residuals = []

        for i in range(len(self.T_data)):
            try:
                M_pred = model(self.T_data[i], self.H_data[i], self.SC_data[i], params)
                if np.isnan(M_pred) or np.isinf(M_pred):
                    residuals.append(1e6)  # 对于无效结果给予大的惩罚
                else:
                    residuals.append(M_pred - self.M_exp[i])
            except Exception as e:
                print(f"计算第{i}个数据点时出错: {e}")
                residuals.append(1e6)

        return np.array(residuals)

    def lmfit_objective(self, params):
        """lmfit专用的目标函数"""
        # 将lmfit的Parameters对象转换为列表
        param_values = [params[name].value for name in params]
        residuals = self.objective_function(param_values)
        return residuals

    def fit_scipy_least_squares(self, initial_params, bounds=None, method='trf'):
        """使用scipy的least_squares进行拟合"""
        print(f"\n=== 使用scipy.least_squares进行拟合 (方法: {method}) ===")
        print(f"初始参数: {initial_params}")

        result = least_squares(
            self.objective_function,
            initial_params,
            bounds=bounds,
            method=method,
            verbose=2,
            max_nfev=500,  # 减少最大评估次数以加快速度
            ftol=1e-6,
            xtol=1e-6
        )

        return result

    def fit_lmfit(self, param_dict):
        """使用lmfit进行拟合，支持更灵活的参数设置"""
        print(f"\n=== 使用lmfit进行拟合 ===")

        # 创建Parameters对象
        params = Parameters()

        # 参数名称列表
        param_names = ['k1', 'kh', 'N0', 'kz', 'kv', 'k_grow', 'kp', 'kn',
                       'a1', 'b1', 'c1', 'a2', 'b2', 'c2', 'nita', 'E_nita']

        # 添加参数
        for i, name in enumerate(param_names):
            if name in param_dict:
                params.add(name, **param_dict[name])
            else:
                # 默认设置
                params.add(name, value=1e-3, min=1e-10, max=1e10)

        # 执行拟合
        result = lm_minimize(self.lmfit_objective, params, method='leastsq', max_nfev=500)

        return result

    def evaluate_fit(self, fitted_params):
        """评估拟合效果"""
        M_pred = []

        print("正在评估拟合效果...")
        for i in range(len(self.T_data)):
            pred = model(self.T_data[i], self.H_data[i], self.SC_data[i], fitted_params)
            M_pred.append(pred)

        M_pred = np.array(M_pred)

        # 过滤无效预测值
        valid_mask = ~(np.isnan(M_pred) | np.isinf(M_pred))
        if np.sum(valid_mask) == 0:
            print("警告: 所有预测值都无效!")
            return M_pred, 0, np.inf, np.inf

        M_exp_valid = self.M_exp[valid_mask]
        M_pred_valid = M_pred[valid_mask]

        # 计算拟合指标
        ss_res = np.sum((M_exp_valid - M_pred_valid) ** 2)
        ss_tot = np.sum((M_exp_valid - np.mean(M_exp_valid)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        rmse = np.sqrt(np.mean((M_exp_valid - M_pred_valid) ** 2))
        mae = np.mean(np.abs(M_exp_valid - M_pred_valid))

        print(f"\n拟合结果评估:")
        print(f"有效数据点: {np.sum(valid_mask)}/{len(M_pred)}")
        print(f"R² = {r_squared:.4f}")
        print(f"RMSE = {rmse:.6f}")
        print(f"MAE = {mae:.6f}")

        return M_pred, r_squared, rmse, mae

    def plot_results(self, fitted_params, save_path=None):
        """绘制拟合结果"""
        M_pred, r2, rmse, mae = self.evaluate_fit(fitted_params)

        # 过滤有效数据
        valid_mask = ~(np.isnan(M_pred) | np.isinf(M_pred))

        plt.figure(figsize=(15, 10))

        # 预测值 vs 实验值散点图
        plt.subplot(2, 3, 1)
        if np.sum(valid_mask) > 0:
            plt.scatter(self.M_exp[valid_mask], M_pred[valid_mask], alpha=0.7, color='blue')
            min_val = min(np.min(self.M_exp[valid_mask]), np.min(M_pred[valid_mask]))
            max_val = max(np.max(self.M_exp[valid_mask]), np.max(M_pred[valid_mask]))
            plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='完美拟合线')
        plt.xlabel('实验值 M_exp')
        plt.ylabel('预测值 M_pred')
        plt.title(f'预测值 vs 实验值\nR² = {r2:.4f}')
        plt.legend()
        plt.grid(True)

        # 残差图
        plt.subplot(2, 3, 2)
        if np.sum(valid_mask) > 0:
            residuals = M_pred[valid_mask] - self.M_exp[valid_mask]
            plt.scatter(range(len(residuals)), residuals, alpha=0.7, color='green')
            plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('数据点索引')
        plt.ylabel('残差 (预测值 - 实验值)')
        plt.title(f'残差分布\nRMSE = {rmse:.6f}')
        plt.grid(True)

        # 按温度分组的对比
        plt.subplot(2, 3, 3)
        colors = plt.cm.tab10(np.linspace(0, 1, len(np.unique(self.T_data))))
        for j, T in enumerate(np.unique(self.T_data)):
            mask = (self.T_data == T) & valid_mask
            if np.sum(mask) > 0:
                plt.scatter(self.SC_data[mask], self.M_exp[mask],
                            label=f'T={T}K (实验)', alpha=0.7, color=colors[j])
                plt.scatter(self.SC_data[mask], M_pred[mask],
                            label=f'T={T}K (预测)', marker='x', alpha=0.9, color=colors[j])
        plt.xlabel('SC (浓度)')
        plt.ylabel('M (孔面积占比)')
        plt.title('按温度分组的结果对比')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True)

        # 按湿度分组的对比
        plt.subplot(2, 3, 4)
        colors = plt.cm.viridis(np.linspace(0, 1, len(np.unique(self.H_data))))
        for j, H in enumerate(np.unique(self.H_data)):
            mask = (self.H_data == H) & valid_mask
            if np.sum(mask) > 0:
                plt.scatter(self.T_data[mask], self.M_exp[mask],
                            label=f'H={H}% (实验)', alpha=0.7, color=colors[j])
                plt.scatter(self.T_data[mask], M_pred[mask],
                            label=f'H={H}% (预测)', marker='x', alpha=0.9, color=colors[j])
        plt.xlabel('T (温度, K)')
        plt.ylabel('M (孔面积占比)')
        plt.title('按湿度分组的结果对比')
        plt.legend()
        plt.grid(True)

        # 残差直方图
        plt.subplot(2, 3, 5)
        if np.sum(valid_mask) > 0:
            residuals = M_pred[valid_mask] - self.M_exp[valid_mask]
            plt.hist(residuals, bins=min(20, len(residuals) // 2), alpha=0.7, edgecolor='black')
        plt.xlabel('残差')
        plt.ylabel('频数')
        plt.title(f'残差分布直方图\nMAE = {mae:.6f}')
        plt.grid(True)

        # 相对误差图
        plt.subplot(2, 3, 6)
        if np.sum(valid_mask) > 0:
            relative_error = (M_pred[valid_mask] - self.M_exp[valid_mask]) / self.M_exp[valid_mask] * 100
            plt.scatter(range(len(relative_error)), relative_error, alpha=0.7, color='orange')
            plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('数据点索引')
        plt.ylabel('相对误差 (%)')
        plt.title('相对误差分布')
        plt.grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


def create_sample_data():
    """创建示例数据 - 请替换为你的实际实验数据"""
    # 这是示例数据，请替换为你的实际实验数据
    np.random.seed(42)  # 保证结果可重现

    data = []
    # 生成不同条件下的数据点
    for T in [298, 308, 318]:  # 温度
        for H in [30, 50, 70]:  # 湿度
            for SC in [10, 15, 20]:  # 浓度
                # 模拟实验结果（这里需要替换为实际数据）
                M_exp = 0.1 + 0.01 * T / 298 + 0.002 * H + 0.005 * SC + np.random.normal(0, 0.02)
                M_exp = max(0, M_exp)  # 确保非负
                data.append([T, H, SC, M_exp])

    df = pd.DataFrame(data, columns=['T', 'H', 'SC', 'M_exp'])
    return df


def main():
    """主函数，演示如何使用参数拟合"""

    # 1. 准备实验数据
    print("=== 加载实验数据 ===")

    # 方法1: 从文件加载数据（推荐）
    try:
        # 尝试从CSV文件加载数据
        experimental_data = pd.read_csv('experimental_data.csv')
        print("从experimental_data.csv加载数据成功")
    except FileNotFoundError:
        print("未找到experimental_data.csv，使用示例数据")
        experimental_data = create_sample_data()
        # 保存示例数据供参考
        experimental_data.to_csv('experimental_data_template.csv', index=False)
        print("示例数据已保存到 experimental_data_template.csv")

    print("\n实验数据预览:")
    print(experimental_data.head(10))

    # 2. 设置初始参数猜测值和边界
    print("\n=== 设置拟合参数 ===")

    # 参数名称
    param_names = ['k1', 'kh', 'N0', 'kz', 'kv', 'k_grow', 'kp', 'kn',
                   'a1', 'b1', 'c1', 'a2', 'b2', 'c2', 'nita', 'E_nita']

    # 初始参数猜测值（基于物理意义调整）
    initial_params = [
        1e-7,  # k1: 蒸发系数
        0.8,  # kh: 湿度系数
        1e16,  # N0: 初始颗粒数密度
        1e-2,  # kz: 碰撞系数
        1e-5,  # kv: 速度系数
        1e-5,  # k_grow: 生长系数
        1e4,  # kp: 孔隙系数
        1e-3,  # kn: 衰减系数
        1e-7,  # a1: Ss温度二次项系数
        1e-4,  # b1: Ss温度一次项系数
        0.05,  # c1: Ss常数项
        1e-7,  # a2: Sc温度二次项系数
        1e-4,  # b2: Sc温度一次项系数
        0.05,  # c2: Sc常数项
        1e-2,  # nita: 参考黏度
        4000  # E_nita: 活化能
    ]

    # 参数边界
    lower_bounds = [
        1e-12, 0.01, 1e12, 1e-8, 1e-12, 1e-12, 1e0, 1e-8,
        -1e-4, -1, -10, -1e-4, -1, -10, 1e-6, 1000
    ]
    upper_bounds = [
        1e-3, 2.0, 1e20, 1e2, 1e-1, 1e-1, 1e8, 1e0,
        1e-4, 1, 10, 1e-4, 1, 10, 1e1, 15000
    ]
    bounds = (lower_bounds, upper_bounds)

    # 3. 创建拟合器
    fitter = ParameterFitter(experimental_data)

    # 4. 方法1：使用scipy.least_squares
    try:
        result_scipy = fitter.fit_scipy_least_squares(initial_params, bounds=bounds, method='trf')

        if result_scipy.success:
            print(f"\nScipy拟合成功!")
            print(f"最终成本函数值: {result_scipy.cost:.6e}")
            print(f"函数评估次数: {result_scipy.nfev}")

            # 输出拟合后的参数
            print(f"\n拟合后的参数 (scipy):")
            for i, (name, value) in enumerate(zip(param_names, result_scipy.x)):
                print(f"{name:8s}: {value:.6e}")

            # 评估拟合效果
            M_pred_scipy, r2_scipy, rmse_scipy, mae_scipy = fitter.evaluate_fit(result_scipy.x)

            # 绘制结果
            print("\n绘制scipy拟合结果...")
            fitter.plot_results(result_scipy.x, save_path='scipy_fit_results.png')

        else:
            print(f"Scipy拟合失败: {result_scipy.message}")
            result_scipy = None

    except Exception as e:
        print(f"Scipy拟合过程出错: {e}")
        result_scipy = None

    # 5. 方法2：使用lmfit（可选，提供更多拟合选项）
    print(f"\n=== 尝试使用lmfit进行拟合 ===")

    # 设置lmfit参数
    lmfit_params = {
        'k1': {'value': 1e-7, 'min': 1e-12, 'max': 1e-3},
        'kh': {'value': 0.8, 'min': 0.01, 'max': 2.0},
        'N0': {'value': 1e16, 'min': 1e12, 'max': 1e20},
        'kz': {'value': 1e-2, 'min': 1e-8, 'max': 1e2},
        'kv': {'value': 1e-5, 'min': 1e-12, 'max': 1e-1},
        'k_grow': {'value': 1e-5, 'min': 1e-12, 'max': 1e-1},
        'kp': {'value': 1e4, 'min': 1e0, 'max': 1e8},
        'kn': {'value': 1e-3, 'min': 1e-8, 'max': 1e0},
        'a1': {'value': 1e-7, 'min': -1e-4, 'max': 1e-4},
        'b1': {'value': 1e-4, 'min': -1, 'max': 1},
        'c1': {'value': 0.05, 'min': -10, 'max': 10},
        'a2': {'value': 1e-7, 'min': -1e-4, 'max': 1e-4},
        'b2': {'value': 1e-4, 'min': -1, 'max': 1},
        'c2': {'value': 0.05, 'min': -10, 'max': 10},
        'nita': {'value': 1e-2, 'min': 1e-6, 'max': 1e1},
        'E_nita': {'value': 4000, 'min': 1000, 'max': 15000}
    }

    try:
        result_lmfit = fitter.fit_lmfit(lmfit_params)

        if result_lmfit.success:
            print(f"\nLmfit拟合成功!")
            print(f"拟合报告:")
            report_fit(result_lmfit)

            # 提取拟合参数
            fitted_params_lmfit = [result_lmfit.params[name].value for name in param_names]

            # 评估拟合效果
            M_pred_lmfit, r2_lmfit, rmse_lmfit, mae_lmfit = fitter.evaluate_fit(fitted_params_lmfit)

        else:
            print(f"Lmfit拟合未成功")
            result_lmfit = None

    except Exception as e:
        print(f"Lmfit拟合过程出错: {e}")
        result_lmfit = None

    # 6. 比较不同方法的结果
    print(f"\n=== 拟合结果总结 ===")

    results_summary = []

    if result_scipy and result_scipy.success:
        _, r2_scipy, rmse_scipy, mae_scipy = fitter.evaluate_fit(result_scipy.x)
        results_summary.append({
            'Method': 'Scipy least_squares',
            'Success': True,
            'R²': r2_scipy,
            'RMSE': rmse_scipy,
            'MAE': mae_scipy,
            'Parameters': result_scipy.x
        })

    if result_lmfit and result_lmfit.success:
        fitted_params_lmfit = [result_lmfit.params[name].value for name in param_names]
        _, r2_lmfit, rmse_lmfit, mae_lmfit = fitter.evaluate_fit(fitted_params_lmfit)
        results_summary.append({
            'Method': 'Lmfit',
            'Success': True,
            'R²': r2_lmfit,
            'RMSE': rmse_lmfit,
            'MAE': mae_lmfit,
            'Parameters': fitted_params_lmfit
        })

    # 选择最佳结果
    if results_summary:
        best_result = max(results_summary, key=lambda x: x['R²'])
        print(f"\n最佳拟合方法: {best_result['Method']}")
        print(f"最佳R²: {best_result['R²']:.4f}")
        print(f"最佳RMSE: {best_result['RMSE']:.6f}")

        # 保存最佳参数
        best_params_df = pd.DataFrame({
            'parameter': param_names,
            'fitted_value': best_result['Parameters'],
            'initial_value': initial_params
        })

        # 保存详细结果
        detailed_results = experimental_data.copy()
        M_pred_best, _, _, _ = fitter.evaluate_fit(best_result['Parameters'])
        detailed_results['M_pred'] = M_pred_best
        detailed_results['residuals'] = M_pred_best - detailed_results['M_exp']
        detailed_results['relative_error'] = (M_pred_best - detailed_results['M_exp']) / detailed_results['M_exp'] * 100

        # 保存到文件
        best_params_df.to_csv('fitted_parameters.csv', index=False)
        detailed_results.to_csv('fitting_results.csv', index=False)

        print(f"\n结果已保存:")
        print(f"- fitted_parameters.csv: 拟合参数")
        print(f"- fitting_results.csv: 详细拟合结果")

        print(f"\n最终拟合参数:")
        for i, (name, value) in enumerate(zip(param_names, best_result['Parameters'])):
            print(f"{name:8s}: {value:.6e}")

        return best_result['Parameters'], best_result
    else:
        print("所有拟合方法都失败了，请检查:")
        print("1. 实验数据是否正确")
        print("2. 初始参数是否合理")
        print("3. 参数边界是否过于严格")
        print("4. 模型是否存在数值问题")
        return None, None


def sensitivity_analysis(fitter, fitted_params, param_names):
    """参数敏感性分析"""
    print(f"\n=== 参数敏感性分析 ===")

    sensitivities = []
    base_cost = np.sum(fitter.objective_function(fitted_params) ** 2)

    for i, param_name in enumerate(param_names):
        # 计算参数变化对目标函数的影响
        delta = fitted_params[i] * 0.01  # 1% 变化
        if abs(delta) < 1e-15:
            delta = 1e-10

        params_plus = fitted_params.copy()
        params_plus[i] += delta

        params_minus = fitted_params.copy()
        params_minus[i] -= delta

        try:
            cost_plus = np.sum(fitter.objective_function(params_plus) ** 2)
            cost_minus = np.sum(fitter.objective_function(params_minus) ** 2)

            # 计算数值梯度
            sensitivity = (cost_plus - cost_minus) / (2 * delta)
            sensitivities.append({
                'parameter': param_name,
                'sensitivity': abs(sensitivity),
                'relative_sensitivity': abs(sensitivity * fitted_params[i] / base_cost) if base_cost > 0 else 0
            })
        except:
            sensitivities.append({
                'parameter': param_name,
                'sensitivity': np.nan,
                'relative_sensitivity': np.nan
            })

    # 排序并显示结果
    sensitivities_df = pd.DataFrame(sensitivities)
    sensitivities_df = sensitivities_df.sort_values('relative_sensitivity', ascending=False)

    print("参数敏感性排序 (相对敏感性):")
    print(sensitivities_df)

    return sensitivities_df


def validate_model_behavior(T_range, H_range, SC_range, fitted_params):
    """验证模型在参数空间内的行为"""
    print(f"\n=== 模型行为验证 ===")

    # 测试极端条件
    test_conditions = [
        (min(T_range), min(H_range), min(SC_range)),
        (max(T_range), max(H_range), max(SC_range)),
        (np.mean(T_range), np.mean(H_range), np.mean(SC_range))
    ]

    print("测试极端条件下的模型输出:")
    for i, (T, H, SC) in enumerate(test_conditions):
        try:
            M = model(T, H, SC, fitted_params)
            print(f"条件{i + 1}: T={T:.1f}K, H={H:.1f}%, SC={SC:.1f} => M={M:.6f}")
        except Exception as e:
            print(f"条件{i + 1}: T={T:.1f}K, H={H:.1f}%, SC={SC:.1f} => 计算失败: {e}")


# 高级拟合选项
def advanced_fitting_options():
    """提供高级拟合选项和技巧"""
    print(f"\n=== 高级拟合技巧 ===")
    print("1. 如果拟合不收敛，尝试:")
    print("   - 调整初始参数猜测值")
    print("   - 放宽参数边界")
    print("   - 使用不同的优化算法 (method='lm', 'trf', 'dogbox')")
    print("   - 增加函数评估次数 (max_nfev)")

    print("\n2. 如果拟合质量不好，尝试:")
    print("   - 检查实验数据质量")
    print("   - 考虑数据预处理（归一化、异常值处理）")
    print("   - 加权最小二乘（给不同数据点不同权重）")
    print("   - 分段拟合（不同条件下使用不同参数）")

    print("\n3. 模型诊断:")
    print("   - 检查残差的随机性")
    print("   - 进行参数敏感性分析")
    print("   - 验证模型在极端条件下的行为")


# 运行拟合程序
if __name__ == "__main__":
    print("开始参数拟合程序...")

    # 执行主拟合流程
    fitted_params, fit_result = main()

    if fitted_params is not None:
        # 创建拟合器实例用于后续分析
        try:
            experimental_data = pd.read_csv('experimental_data.csv')
        except FileNotFoundError:
            experimental_data = create_sample_data()

        fitter = ParameterFitter(experimental_data)
        param_names = ['k1', 'kh', 'N0', 'kz', 'kv', 'k_grow', 'kp', 'kn',
                       'a1', 'b1', 'c1', 'a2', 'b2', 'c2', 'nita', 'E_nita']

        # 进行敏感性分析
        try:
            sensitivities = sensitivity_analysis(fitter, fitted_params, param_names)
            sensitivities.to_csv('parameter_sensitivity.csv', index=False)
            print("敏感性分析结果已保存到 parameter_sensitivity.csv")
        except Exception as e:
            print(f"敏感性分析出错: {e}")

        # 验证模型行为
        try:
            validate_model_behavior(
                experimental_data['T'].values,
                experimental_data['H'].values,
                experimental_data['SC'].values,
                fitted_params
            )
        except Exception as e:
            print(f"模型验证出错: {e}")

        # 显示高级选项
        advanced_fitting_options()

        print(f"\n=== 拟合完成 ===")
        print("请检查生成的图表和CSV文件以评估拟合质量。")

    else:
        print("拟合失败，请检查数据和参数设置。")


def load_your_data():
    """
    数据加载模板函数
    请修改此函数来加载你的实际实验数据
    """
    print("请按以下格式准备你的实验数据:")
    print("CSV文件应包含以下列:")
    print("- T: 温度 (K)")
    print("- H: 湿度 (%)")
    print("- SC: 浓度")
    print("- M_exp: 实验测得的孔面积占比")

    excel_file = pd.ExcelFile('../../校训A题/附件2.xlsx')
    df = excel_file.parse('Sheet1')

    # 数据预处理
    df.columns = ['编号', '温度 （°C）', '湿度 (%)', '固含量 (%)', '孔面积占比 (%)']
    df = df[11:].reset_index(drop=True)  # 从第12行开始取数据

    # 提取数据并转换温度为开尔文
    T_data = df['温度 （°C）'].astype(float).values + 273.15
    H_data = df['湿度 (%)'].astype(float).values
    SC_data = df['固含量 (%)'].astype(float).values
    target_data = df['孔面积占比 (%)'].astype(float).values

    # 1. 准备实验数据 (示例数据，请替换为你的实际数据)
    # 数据格式：每行包含 T(温度), H(湿度), SC(浓度), M_exp(实验测得的孔面积占比)
    experimental_data = pd.DataFrame({
        'T': T_data,  # 温度 K
        'H': H_data,  # 湿度 %
        'SC': SC_data,  # 浓度
        'M_exp': target_data  # 实验结果
    })

    return experimental_data


# 自定义权重拟合函数（可选）
def weighted_fitting(fitter, initial_params, bounds, weights=None):
    """
    加权最小二乘拟合
    weights: 权重数组，长度应与数据点数量相同
    """
    if weights is None:
        weights = np.ones(len(fitter.M_exp))

    def weighted_objective(params):
        residuals = fitter.objective_function(params)
        return residuals * np.sqrt(weights)

    result = least_squares(
        weighted_objective,
        initial_params,
        bounds=bounds,
        method='trf',
        verbose=1,
        max_nfev=300
    )

    return result


print("程序加载完成！")
print("运行方式:")
print("1. 准备实验数据文件 'experimental_data.csv'")
print("2. 运行 main() 函数开始拟合")
print("3. 检查生成的图表和结果文件")
print("\n或者直接运行整个脚本:")
print("python 先后模型.py")