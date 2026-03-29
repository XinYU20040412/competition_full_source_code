import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.integrate import solve_ivp
from math import pi, exp, sqrt
import matplotlib.pyplot as plt
import pandas as pd

# 物理常数
PHYS_CONST = {
    'R': 8.314,
    'kB': 1.38e-23,
    'ms0': 6e-3,
    'rho_s': 1.26e3,  # kg/m3
    'mDMF': 24e-3,
    'rho_DMF': 0.944e3,
    'rho_c': 1.30e3,
    'term_threshold': 1e-5,  # 终止条件阈值
    't_max': 36000,  # 最大积分时间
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

    def system_of_equations(self, t, y):
        """微分方程组定义"""
        dydt = np.zeros_like(y)
        # y0: mDMF_t, y1:  MCOLLISION, y2: Mabsorb
        # 计算析出量
        ms_out = max(0.0, self.ms_out(y[0]) - y[1] - y[2])
        mc_out = max(0.0, self.mc_out(y[0]))
        # 计算蒸发速率
        dydt[0] = -self._vvap_(y[0], ms_out, mc_out)
        # 计算碰撞和吸收
        dydt[1] = self.collision(t, mc_out, ms_out, y[0])
        dydt[2] = self.absorb(mc_out, ms_out, y[0], y[1] + y[2])

        return dydt

    def termination_event(self, t, y):
        """终止条件检查"""
        current_vvap = self._vvap_(y[0], y[1], y[2])
        return current_vvap - PHYS_CONST['term_threshold']

    termination_event.terminal = True
    termination_event.direction = -1  # 只检测从上方穿过阈值


def model(T, H, SC, params):
    """主模型函数"""
    try:
        # 创建模型实例
        phys_model = PhysicalModel(T, H, SC, params)

        # 初始条件
        y0 = [PHYS_CONST['mDMF'], 0.0, 0.0]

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
        M = phys_model.kp * (sol.y[1, -1] + sol.y[2, -1])
        return M
    except Exception as e:
        print(f"模型计算出错: {e}")
        return np.nan


class ParameterFitter:
    """参数拟合类"""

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

    def fit_parameters(self, initial_params, bounds=None, method='lm'):
        """
        拟合参数
        initial_params: 初始参数猜测值 (16个参数)
        bounds: 参数边界，格式为 (lower_bounds, upper_bounds)
        method: 优化方法 ('lm', 'trf', 'dogbox')
        """
        print("开始参数拟合...")
        print(f"实验数据点数: {len(self.M_exp)}")
        print(f"初始参数: {initial_params}")

        # 执行最小二乘拟合
        result = least_squares(
            self.objective_function,
            initial_params,
            bounds=bounds,
            method=method,
            verbose=2,  # 显示拟合过程
            max_nfev=1000  # 最大函数评估次数
        )

        return result

    def evaluate_fit(self, fitted_params):
        """评估拟合效果"""
        M_pred = []

        for i in range(len(self.T_data)):
            pred = model(self.T_data[i], self.H_data[i], self.SC_data[i], fitted_params)
            M_pred.append(pred)

        M_pred = np.array(M_pred)

        # 计算拟合指标
        ss_res = np.sum((self.M_exp - M_pred) ** 2)
        ss_tot = np.sum((self.M_exp - np.mean(self.M_exp)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        rmse = np.sqrt(np.mean((self.M_exp - M_pred) ** 2))
        mae = np.mean(np.abs(self.M_exp - M_pred))

        print(f"\n拟合结果评估:")
        print(f"R² = {r_squared:.4f}")
        print(f"RMSE = {rmse:.6f}")
        print(f"MAE = {mae:.6f}")

        return M_pred, r_squared, rmse, mae

    def plot_results(self, fitted_params, save_path=None):
        """绘制拟合结果"""
        M_pred, _, _, _ = self.evaluate_fit(fitted_params)

        plt.figure(figsize=(10, 8))

        # 预测值 vs 实验值散点图
        plt.subplot(2, 2, 1)
        plt.scatter(self.M_exp, M_pred, alpha=0.7)
        plt.plot([min(self.M_exp), max(self.M_exp)], [min(self.M_exp), max(self.M_exp)], 'r--', label='完美拟合线')
        plt.xlabel('实验值 M_exp')
        plt.ylabel('预测值 M_pred')
        plt.title('预测值 vs 实验值')
        plt.legend()
        plt.grid(True)

        # 残差图
        plt.subplot(2, 2, 2)
        residuals = M_pred - self.M_exp
        plt.scatter(range(len(residuals)), residuals, alpha=0.7)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('数据点索引')
        plt.ylabel('残差 (预测值 - 实验值)')
        plt.title('残差分布')
        plt.grid(True)

        # 按温度分组的对比
        plt.subplot(2, 2, 3)
        for T in np.unique(self.T_data):
            mask = self.T_data == T
            plt.scatter(self.SC_data[mask], self.M_exp[mask], label=f'T={T}K (实验)', alpha=0.7)
            plt.scatter(self.SC_data[mask], M_pred[mask], label=f'T={T}K (预测)', marker='x', alpha=0.7)
        plt.xlabel('SC')
        plt.ylabel('M')
        plt.title('按温度分组的结果对比')
        plt.legend()
        plt.grid(True)

        # 残差直方图
        plt.subplot(2, 2, 4)
        plt.hist(residuals, bins=20, alpha=0.7, edgecolor='black')
        plt.xlabel('残差')
        plt.ylabel('频数')
        plt.title('残差分布直方图')
        plt.grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


# 示例使用代码
def main():
    """主函数，演示如何使用参数拟合"""
    excel_file = pd.ExcelFile("C:/Users/ASUS/Desktop/附件2.xlsx")
    df = excel_file.parse('Sheet1')

    # 数据预处理
    df.columns = ['编号', '温度 （°C）', '湿度 (%)', '固含量 (%)', '孔面积占比 (%)']
    df = df[11:].reset_index(drop=True)  # 从第12行开始取数据

    # 提取数据并转换温度为开尔文
    T_data = df['温度 （°C）'].astype(float).values 
    H_data = df['湿度 (%)'].astype(float).values
    SC_data = df['固含量 (%)'].astype(float).values
    target_data = df['孔面积占比 (%)'].astype(float).values

    # 1. 准备实验数据 (示例数据，请替换为你的实际数据)
    # 数据格式：每行包含 T(温度), H(湿度), SC(浓度), M_exp(实验测得的孔面积占比)
    experimental_data = pd.DataFrame({
        'T': T_data,  # 温度 K
        'H': H_data,  # 湿度 %
        'SC': SC_data,  # 浓度
        'M_exp': target_data # 实验结果
    })

    print("实验数据:")
    print(experimental_data)

    # 2. 设置初始参数猜测值 (16个参数)
    # [k1, kh, N0, kz, kv, k_grow, kp, kn, a1, b1, c1, a2, b2, c2, nita, E_nita]
    initial_params = [
        1e-6,  # k1: 蒸发系数
        0.5,  # kh: 湿度系数
        1e15,  # N0: 初始颗粒数密度
        1e-3,  # kz: 碰撞系数
        1e-6,  # kv: 速度系数
        1e-6,  # k_grow: 生长系数
        1e3,  # kp: 孔隙系数
        1e-4,  # kn: 衰减系数
        1e-6,  # a1: Ss温度二次项系数
        1e-3,  # b1: Ss温度一次项系数
        0.1,  # c1: Ss常数项
        1e-6,  # a2: Sc温度二次项系数
        1e-3,  # b2: Sc温度一次项系数
        0.1,  # c2: Sc常数项
        1e-3,  # nita: 参考黏度
        3000  # E_nita: 活化能
    ]

    # 3. 设置参数边界（可选，防止参数取不合理的值）
    lower_bounds = [
        1e-10, 0.01, 1e10, 1e-6, 1e-10, 1e-10, 1e-3, 1e-6,
        -1e-3, -1, -10, -1e-3, -1, -10, 1e-6, 100
    ]
    upper_bounds = [
        1e-2, 2.0, 1e20, 1e0, 1e-2, 1e-2, 1e6, 1e-1,
        1e-3, 1, 10, 1e-3, 1, 10, 1e0, 10000
    ]
    bounds = (lower_bounds, upper_bounds)

    # 4. 创建拟合器并执行拟合
    fitter = ParameterFitter(experimental_data)

    try:
        # 执行拟合
        result = fitter.fit_parameters(initial_params, bounds=bounds, method='trf')

        print(f"\n拟合完成!")
        print(f"拟合是否成功: {result.success}")
        print(f"拟合信息: {result.message}")
        print(f"函数评估次数: {result.nfev}")
        print(f"最终成本函数值: {result.cost:.6e}")

        # 输出拟合后的参数
        param_names = ['k1', 'kh', 'N0', 'kz', 'kv', 'k_grow', 'kp', 'kn',
                       'a1', 'b1', 'c1', 'a2', 'b2', 'c2', 'nita', 'E_nita']

        print(f"\n拟合后的参数:")
        for i, (name, value) in enumerate(zip(param_names, result.x)):
            print(f"{name}: {value:.6e}")

        # 5. 评估拟合效果
        fitter.evaluate_fit(result.x)

        # 6. 绘制结果
        fitter.plot_results(result.x)

        # 7. 保存拟合结果
        results_df = experimental_data.copy()
        M_pred, _, _, _ = fitter.evaluate_fit(result.x)
        results_df['M_pred'] = M_pred
        results_df['residuals'] = M_pred - results_df['M_exp']

        print(f"\n详细结果:")
        print(results_df)

        return result.x, result

    except Exception as e:
        print(f"拟合过程中出现错误: {e}")
        return None, None


# 运行拟合
if __name__ == "__main__":
    fitted_params, fit_result = main()

    # 可以将结果保存到文件
    if fitted_params is not None:
        # 保存参数到文件
        param_names = ['k1', 'kh', 'N0', 'kz', 'kv', 'k_grow', 'kp', 'kn',
                       'a1', 'b1', 'c1', 'a2', 'b2', 'c2', 'nita', 'E_nita']

        params_df = pd.DataFrame({
            'parameter': param_names,
            'fitted_value': fitted_params
        })

        params_df.to_csv('fitted_parameters.csv', index=False)
        print(f"\n拟合参数已保存到 fitted_parameters.csv")