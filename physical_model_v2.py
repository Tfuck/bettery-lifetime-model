"""
物理退化模型 v2 - 多应力耦合Arrhenius + Eyring + 湿度模型
"""
import numpy as np
from scipy import stats
from scipy.optimize import minimize


class AdvancedDegradationModel:
    """
    先进多应力退化模型，融合了：
    1. Arrhenius (温度加速)
    2. Eyring (湿度/温度耦合)
    3. Coffin-Manson (温度循环)
    4. 光强指数
    5. 光照-温度协同效应
    """

    def __init__(self, Ea=0.65, alpha=0.45, beta_h=1.2, gamma_c=0.3,
                 eta_syn=0.15, A=1e5, P0=100.0):
        """
        参数:
            Ea: 活化能 (eV)
            alpha: 光强指数
            beta_h: 湿度敏感指数
            gamma_c: 温度循环敏感指数
            eta_syn: 光照-温度协同系数
            A: 指前因子
            P0: 初始效率 (%)
        """
        self.Ea = Ea
        self.alpha = alpha
        self.beta_h = beta_h
        self.gamma_c = gamma_c
        self.eta_syn = eta_syn
        self.A = A
        self.P0 = P0
        self.kB = 8.617e-5  # 玻尔兹曼常数 (eV/K)
        self.T_ref = 55 + 273.15  # 参考温度 (K)

    def degradation_rate(self, temp_c, irradiance=1.0, humidity=50,
                         temp_amplitude=0, cycling_freq=0):
        """
        综合退化速率:
        k = A * exp(-Ea/kB*(1/T - 1/T_ref)) * I^alpha 
            * (RH/RH_ref)^beta_h 
            * [1 + gamma_c * (dT)^2 * f_cyc]
            * [1 + eta_syn * I * (T - T_amb)/T_amb]

        temp_c: 温度 (°C)
        irradiance: 相对光强 (0-1.5)
        humidity: 相对湿度 (%)
        temp_amplitude: 温度循环幅度 (°C)
        cycling_freq: 温度循环频率 (cycles/day)
        """
        T_k = temp_c + 273.15

        # Arrhenius项 (以55°C为参考)
        arrhenius = np.exp(-self.Ea / self.kB * (1/T_k - 1/self.T_ref))

        # 光强项
        light = irradiance ** self.alpha

        # 湿度项 (RH_ref = 50%)
        rh_ref = 50.0
        humidity_term = (humidity / rh_ref) ** self.beta_h if humidity > 0 else 1.0

        # 温度循环项 (Coffin-Manson)
        cycle_term = 1.0
        if temp_amplitude > 0 and cycling_freq > 0:
            # dT越大、频率越高，损伤越大
            cycle_term = 1 + self.gamma_c * (temp_amplitude / 20) ** 2 * min(cycling_freq, 3)

        # 光照-温度协同效应
        T_amb = 25 + 273.15  # 环境温度基准 (K)
        syn_term = 1 + self.eta_syn * irradiance * max(0, (T_k - T_amb) / T_amb)

        k = self.A * arrhenius * light * humidity_term * cycle_term * syn_term

        return k

    def efficiency(self, time_hours, temp_c, irradiance=1.0, humidity=50,
                   temp_amplitude=0, cycling_freq=0):
        """计算效率随时间衰减"""
        k = self.degradation_rate(temp_c, irradiance, humidity,
                                  temp_amplitude, cycling_freq)
        return self.P0 * np.exp(-k * time_hours)

    def time_to_threshold(self, threshold_pct, temp_c, irradiance=1.0,
                          humidity=50, temp_amplitude=0, cycling_freq=0):
        """计算达到指定效率阈值的时间 (小时)"""
        k = self.degradation_rate(temp_c, irradiance, humidity,
                                  temp_amplitude, cycling_freq)
        return -np.log(threshold_pct / self.P0) / k

    def t80_days(self, temp_c, irradiance=1.0, humidity=50,
                 temp_amplitude=0, cycling_freq=0):
        """计算T80 (天)"""
        hours = self.time_to_threshold(80, temp_c, irradiance,
                                       humidity, temp_amplitude, cycling_freq)
        return hours / 24

    def t90_days(self, temp_c, irradiance=1.0, humidity=50,
                 temp_amplitude=0, cycling_freq=0):
        """计算T90 (天)"""
        hours = self.time_to_threshold(90, temp_c, irradiance,
                                       humidity, temp_amplitude, cycling_freq)
        return hours / 24

    def acceleration_factor(self, cond1, cond2):
        """
        计算综合加速因子
        cond1, cond2: dict with keys 'temp_c', 'irradiance', 'humidity'等
        """
        k1 = self.degradation_rate(**cond1)
        k2 = self.degradation_rate(**cond2)
        return k2 / k1

    def sensitivity_analysis(self, base_temp=65, base_irr=1.0, base_hum=50):
        """参数敏感性分析：每个参数变化10%对寿命的影响"""
        base_t80 = self.t80_days(base_temp, base_irr, base_hum)

        sensitivities = {}

        # Ea 敏感性
        for delta in [-0.1, -0.05, 0.05, 0.1]:
            old_Ea = self.Ea
            self.Ea = old_Ea * (1 + delta)
            new_t80 = self.t80_days(base_temp, base_irr, base_hum)
            sensitivities[f'Ea_{delta:+.0%}'] = (new_t80 - base_t80) / base_t80 * 100
            self.Ea = old_Ea

        # Alpha 敏感性
        for delta in [-0.1, -0.05, 0.05, 0.1]:
            old_a = self.alpha
            self.alpha = old_a * (1 + delta)
            new_t80 = self.t80_days(base_temp, base_irr, base_hum)
            sensitivities[f'alpha_{delta:+.0%}'] = (new_t80 - base_t80) / base_t80 * 100
            self.alpha = old_a

        # beta_h 敏感性
        for delta in [-0.1, -0.05, 0.05, 0.1]:
            old_b = self.beta_h
            self.beta_h = old_b * (1 + delta)
            new_t80 = self.t80_days(base_temp, base_irr, base_hum + 20)
            sensitivities[f'beta_h_{delta:+.0%}'] = (new_t80 - base_t80) / base_t80 * 100
            self.beta_h = old_b

        return sensitivities


class DegradationPathModel:
    """
    退化路径模型 - 考虑非线性退化路径和路径不确定性
    使用Wiener过程或Gamma过程建模退化
    """

    def __init__(self, drift_func, sigma=0.05):
        """
        drift_func: 漂移函数, 接受时间返回期望退化量
        sigma: 扩散系数 (退化路径波动)
        """
        self.drift = drift_func
        self.sigma = sigma

    def simulate_path(self, time_grid, n_paths=100, seed=None):
        """
        使用Wiener过程模拟多条退化路径

        time_grid: 时间点数组 (小时)
        n_paths: 模拟路径数
        seed: 随机种子

        返回: (路径矩阵, 失效时间分布)
        """
        if seed is not None:
            np.random.seed(seed)

        dt = np.diff(time_grid)
        n_steps = len(dt)
        n_points = len(time_grid)

        # 漂移项 (期望退化)
        mu = self.drift(time_grid)

        # 模拟Wiener过程路径
        paths = np.zeros((n_paths, n_points))
        paths[:, 0] = mu[0]

        for i in range(n_paths):
            dW = np.random.normal(0, np.sqrt(dt), n_steps)
            for j in range(n_steps):
                # dX = d(mu) + sigma * dW
                paths[i, j + 1] = mu[j + 1] + self.sigma * np.cumsum(dW)[j]

        # 计算失效时间 (退化到80%)
        failure_time_80 = np.full(n_paths, np.nan)
        failure_time_90 = np.full(n_paths, np.nan)

        for i in range(n_paths):
            # T80: 退化到80% (即损伤 = 20%)
            idx_80 = np.where(paths[i] >= 20.0)[0]
            if len(idx_80) > 0:
                # 线性插值精确失效时间
                idx = idx_80[0]
                if idx > 0:
                    t1, t2 = time_grid[idx - 1], time_grid[idx]
                    d1, d2 = paths[i, idx - 1], paths[i, idx]
                    failure_time_80[i] = t1 + (20 - d1) * (t2 - t1) / (d2 - d1)
                else:
                    failure_time_80[i] = time_grid[idx]

            # T90
            idx_90 = np.where(paths[i] >= 10.0)[0]
            if len(idx_90) > 0:
                idx = idx_90[0]
                if idx > 0:
                    t1, t2 = time_grid[idx - 1], time_grid[idx]
                    d1, d2 = paths[i, idx - 1], paths[i, idx]
                    failure_time_90[i] = t1 + (10 - d1) * (t2 - t1) / (d2 - d1)
                else:
                    failure_time_90[i] = time_grid[idx]

        failure_time_80 = failure_time_80[~np.isnan(failure_time_80)]
        failure_time_90 = failure_time_90[~np.isnan(failure_time_90)]

        result = {
            'paths': paths,
            'time_grid': time_grid,
            't80_mean': np.mean(failure_time_80) if len(failure_time_80) > 0 else np.inf,
            't80_std': np.std(failure_time_80) if len(failure_time_80) > 0 else np.inf,
            't80_median': np.median(failure_time_80) if len(failure_time_80) > 0 else np.inf,
            't80_5pct': np.percentile(failure_time_80, 5) if len(failure_time_80) > 0 else np.inf,
            't80_95pct': np.percentile(failure_time_80, 95) if len(failure_time_80) > 0 else np.inf,
            't90_mean': np.mean(failure_time_90) if len(failure_time_90) > 0 else np.inf,
            't90_std': np.std(failure_time_90) if len(failure_time_90) > 0 else np.inf,
            't90_median': np.median(failure_time_90) if len(failure_time_90) > 0 else np.inf,
        }

        # 使用对数正态分布拟合失效时间
        if len(failure_time_80) > 3:
            shape, loc, scale = stats.lognorm.fit(failure_time_80 / 24, floc=0)  # 转换为天
            result['t80_lognorm_shape'] = shape
            result['t80_lognorm_scale'] = scale
            # 拟合优度 (K-S检验)
            ks_stat, ks_p = stats.kstest(failure_time_80 / 24, 'lognorm',
                                          args=(shape, 0, scale))
            result['t80_ks_pvalue'] = ks_p

        return result

    def reliability_function(self, t, path_result):
        """计算可靠性函数 R(t) = P(T > t)"""
        return 1 - stats.lognorm.cdf(t / 24,
                                      path_result['t80_lognorm_shape'],
                                      0,
                                      path_result['t80_lognorm_scale'])

    def hazard_rate(self, t, path_result):
        """计算风险函数 h(t) = f(t)/R(t)"""
        shape = path_result['t80_lognorm_shape']
        scale = path_result['t80_lognorm_scale']
        pdf = stats.lognorm.pdf(t / 24, shape, 0, scale)
        sf = stats.lognorm.sf(t / 24, shape, 0, scale)
        return pdf / sf if sf > 0 else np.inf
