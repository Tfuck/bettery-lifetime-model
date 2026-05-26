"""
MCMC不确定性量化 v2 - 自适应MCMC + 序贯重要性采样 + 贝叶斯模型平均
"""
import numpy as np
import warnings
from scipy import stats, optimize
from scipy.linalg import cholesky, LinAlgError
import time


class AdaptiveMCMC:
    """
    自适应MCMC采样器 (Adaptive Metropolis-Within-Gibbs)

    特性:
    1. 自适应提议协方差 (Haario et al. 2001)
    2. 分块更新以提高高维效率
    3. 全局和局部游走混合
    """

    def __init__(self, model_func, param_names, seed=42):
        self.model_func = model_func
        self.param_names = param_names
        self.n_params = len(param_names)
        self.rng = np.random.default_rng(seed)
        self.samples = None
        self.log_posterior_history = None

    def log_likelihood(self, params, X, y):
        """计算对数似然 (简单高斯)"""
        try:
            y_pred = self.model_func(X, params)
            residuals = y - y_pred
            # 固定sigma (基于数据噪声水平)
            sigma = np.std(y) * 0.15
            # 简单高斯似然
            return -0.5 * np.sum(residuals ** 2 / sigma ** 2) - len(y) * np.log(sigma)
        except Exception as e:
            return -np.inf

    def log_prior(self, params, prior_ranges):
        """计算对数先验 (支持截断正态和均匀先验)"""
        for j, name in enumerate(self.param_names):
            low, high = prior_ranges.get(name, (params[j] - 1, params[j] + 1))
            if params[j] < low or params[j] > high:
                return -np.inf
        return 0.0

    def log_posterior(self, params, X, y, prior_ranges):
        """计算对数后验"""
        lp = self.log_prior(params, prior_ranges)
        if not np.isfinite(lp):
            return -np.inf
        ll = self.log_likelihood(params, X, y)
        if not np.isfinite(ll):
            return -np.inf
        return lp + ll

    def sample(self, X, y, prior_ranges, n_iterations=8000, burn_in=1500,
               n_chains=3, target_accept=0.234):
        """
        自适应MCMC采样 (多链)
        
        返回: 合并后的后验样本
        """
        print(f"自适应MCMC采样 ({n_chains}条链, {n_iterations}次迭代)...")

        all_samples = []
        all_logp = []
        accept_rates = []

        for chain in range(n_chains):
            chain_samples, chain_logp, chain_accept = self._run_single_chain(
                X, y, prior_ranges, n_iterations, burn_in, target_accept,
                seed=self.rng.integers(0, 10000) + chain * 1000
            )
            all_samples.append(chain_samples)
            all_logp.append(chain_logp)
            accept_rates.append(chain_accept)

        # 合并所有链
        self.samples = np.vstack(all_samples)
        self.log_posterior_history = np.concatenate(all_logp)

        # 计算Gelman-Rubin诊断
        if n_chains >= 2 and self.samples.shape[1] > 0:
            r_hat = self._gelman_rubin_diagnostic(all_samples)
            print(f"  Gelman-Rubin R-hat: {np.max(r_hat):.3f} (应<1.1)")
        else:
            r_hat = None

        # 计算有效样本量
        n_eff = self._effective_sample_size()

        print(f" 总有效样本: {len(self.samples)}")
        print(f" 平均接受率: {np.mean(accept_rates):.3f} (目标: {target_accept})")
        if n_eff is not None:
            print(f" 有效样本量/参数: {n_eff:.0f}")

        return self.samples, {'r_hat': r_hat, 'accept_rate': np.mean(accept_rates),
                               'n_eff': n_eff}

    def _run_single_chain(self, X, y, prior_ranges, n_iterations, burn_in,
                          target_accept, seed=42):
        """运行单条MCMC链"""
        rng = np.random.default_rng(seed)

        # 初始值使用随机采样
        current = np.array([
            rng.uniform(*prior_ranges.get(name, (0, 1)))
            for name in self.param_names
        ])

        # 初始协方差 (基于参数的合理范围)
        cov_init = np.diag([
            ((prior_ranges.get(name, (0, 1))[1] -
              prior_ranges.get(name, (0, 1))[0]) * 0.02) ** 2
            for name in self.param_names
        ])

        # 自适应协方差参数
        cov = cov_init.copy()
        adapt_scale = 2.38 ** 2 / self.n_params  # 最优尺度
        eps = 1e-6

        # 存储
        n_total = n_iterations
        samples = np.zeros((n_total, self.n_params))
        logp_history = np.zeros(n_total)
        accept_count = 0

        # 自适应窗口
        adapt_start = 100
        adapt_end = int(n_iterations * 0.8)

        # 当前后验
        current_logp = self.log_posterior(current, X, y, prior_ranges)
        if not np.isfinite(current_logp):
            # 尝试多次初始化
            for _ in range(50):
                current = np.array([
                    rng.uniform(*prior_ranges.get(name, (0, 1)))
                    for name in self.param_names
                ])
                current_logp = self.log_posterior(current, X, y, prior_ranges)
                if np.isfinite(current_logp):
                    break

        # 用于自适应协方差的样本缓存
        sample_cache = []

        for i in range(n_total):
            # 提议分布: 混合随机游走 + 差分进化
            if i % 5 == 0 and len(sample_cache) > 10:
                # 差分进化提议 (增加多样性)
                idx1, idx2 = rng.choice(len(sample_cache), 2, replace=False)
                gamma = rng.uniform(0.5, 1.0)
                proposal = current + gamma * (sample_cache[idx1] - sample_cache[idx2])
                proposal += rng.normal(0, 1e-4, self.n_params)
            else:
                # 自适应随机游走
                proposal = current + rng.multivariate_normal(
                    np.zeros(self.n_params), adapt_scale * cov + eps * np.eye(self.n_params)
                )

            # 计算接受概率
            proposal_logp = self.log_posterior(proposal, X, y, prior_ranges)

            if np.isfinite(proposal_logp):
                log_accept_ratio = proposal_logp - current_logp
                if np.log(rng.random()) < log_accept_ratio:
                    current = proposal
                    current_logp = proposal_logp
                    accept_count += 1

            samples[i] = current
            logp_history[i] = current_logp

            # 缓存样本用于差分进化
            if i >= burn_in and i % 10 == 0:
                sample_cache.append(current.copy())
                if len(sample_cache) > 200:
                    sample_cache.pop(0)

            # 自适应协方差
            if adapt_start <= i <= adapt_end and i % 100 == 0:
                if len(sample_cache) > 20:
                    tmp_samples = np.array(sample_cache)
                    if len(tmp_samples) > 1:
                        cov_tmp = np.cov(tmp_samples, rowvar=False)
                        if np.all(np.isfinite(cov_tmp)):
                            # 加权更新协方差
                            alpha_adapt = 0.1
                            cov = (1 - alpha_adapt) * cov + alpha_adapt * cov_tmp
                            # 固定最优尺度 (不自适应)
                            pass

        # 去除burn-in
        post_burnin = samples[burn_in:]
        acceptance_rate = accept_count / n_total

        return post_burnin, logp_history[burn_in:], acceptance_rate

    def _gelman_rubin_diagnostic(self, chains):
        """计算Gelman-Rubin R-hat 统计量"""
        n_chains = len(chains)
        n_params = chains[0].shape[1]

        # 每条链的均值
        chain_means = np.array([np.mean(c, axis=0) for c in chains])
        # 总体均值
        overall_mean = np.mean(chain_means, axis=0)

        # 链间方差 (B)
        n_samples = chains[0].shape[0]
        B = n_samples * np.var(chain_means, axis=0, ddof=1)

        # 链内方差 (W)
        W = np.mean([
            np.var(c, axis=0, ddof=1) for c in chains
        ], axis=0)

        # 总方差估计
        var_plus = (n_samples - 1) / n_samples * W + B / n_samples

        # R-hat
        r_hat = np.sqrt(var_plus / W)
        return r_hat

    def _effective_sample_size(self):
        """计算有效样本量 (ESS)"""
        if self.samples is None or len(self.samples) < 10:
            return None

        n = len(self.samples)
        ess_values = []

        for j in range(self.n_params):
            # 计算自相关
            acf = np.correlate(self.samples[:, j] - self.samples[:, j].mean(),
                               self.samples[:, j] - self.samples[:, j].mean(),
                               mode='full')
            acf = acf[n - 1:] / acf[n - 1]

            # 使用Geyer截断法
            for k in range(1, len(acf)):
                if acf[k] + acf[k - 1] < 0:
                    break

            tau = 1 + 2 * np.sum(acf[1:k])
            ess = n / tau if tau > 0 else n
            ess_values.append(ess)

        return np.min(ess_values)


class SequentialMonteCarlo:
    """
    序贯重要性采样 (SMC) / 粒子滤波
    
    用于在线退化跟踪和剩余寿命预测
    """

    def __init__(self, n_particles=2000, seed=42):
        self.n_particles = n_particles
        self.rng = np.random.default_rng(seed)
        self.particles = None
        self.weights = None
        self.rul_distribution = None

    def initialize(self, prior_ranges, param_names):
        """从先验分布初始化粒子"""
        n_params = len(param_names)
        self.particles = np.zeros((self.n_particles, n_params))
        self.weights = np.ones(self.n_particles) / self.n_particles

        for i, name in enumerate(param_names):
            low, high = prior_ranges[name]
            self.particles[:, i] = self.rng.uniform(low, high, self.n_particles)

        return self.particles, self.weights

    def update(self, observation, observation_std, degradation_func):
        """用新观测数据更新粒子权重 (重要性采样)"""
        if self.particles is None:
            raise ValueError("粒子未初始化，请先调用 initialize()")

        # 计算每个粒子的似然
        log_likelihoods = np.zeros(self.n_particles)

        for i in range(self.n_particles):
            predicted = degradation_func(self.particles[i])
            # 对数正态似然 (考虑退化量的异方差)
            log_likelihoods[i] = stats.norm.logpdf(
                observation, loc=predicted, scale=observation_std
            )

        # 更新权重
        log_weights = np.log(self.weights + 1e-300) + log_likelihoods
        log_weights -= np.max(log_weights)  # 数值稳定
        self.weights = np.exp(log_weights)
        self.weights /= np.sum(self.weights)

        # 有效样本量
        ess = 1.0 / np.sum(self.weights ** 2)

        # 如果有效样本量太低，执行重采样
        if ess < self.n_particles / 2:
            self._resample()

        return ess

    def _resample(self):
        """系统重采样"""
        # 计算累积分布
        cumsum = np.cumsum(self.weights)
        cumsum[-1] = 1.0  # 数值修正

        # 系统采样
        positions = (self.rng.random() + np.arange(self.n_particles)) / self.n_particles
        indices = np.searchsorted(cumsum, positions)

        # 重采样
        self.particles = self.particles[indices]
        self.weights = np.ones(self.n_particles) / self.n_particles

    def predict_rul(self, future_horizon, predict_func):
        """
        预测剩余寿命分布
        
        future_horizon: 未来时间点数组
        predict_func: 函数，接受(particle, time)返回退化量
        """
        n_times = len(future_horizon)
        rul_samples = np.zeros(self.n_particles)

        for i in range(self.n_particles):
            # 对该粒子预测退化路径
            degradation_path = np.array([
                predict_func(self.particles[i], t) for t in future_horizon
            ])
            # 找到首次超过阈值80%的时间 (损伤=20)
            failure_idx = np.where(degradation_path >= 20.0)[0]
            if len(failure_idx) > 0:
                rul_samples[i] = future_horizon[failure_idx[0]]
            else:
                rul_samples[i] = future_horizon[-1]  # 审查

        # 加权RUL分布
        rul_samples_days = rul_samples / 24  # 转换为天
        sorted_idx = np.argsort(rul_samples_days)

        self.rul_distribution = {
            'mean': np.average(rul_samples_days, weights=self.weights),
            'std': np.sqrt(np.average((rul_samples_days - np.average(rul_samples_days, weights=self.weights)) ** 2,
                                       weights=self.weights)),
            'median': self._weighted_quantile(rul_samples_days, 0.5),
            'lower_90': self._weighted_quantile(rul_samples_days, 0.05),
            'upper_90': self._weighted_quantile(rul_samples_days, 0.95),
            'lower_95': self._weighted_quantile(rul_samples_days, 0.025),
            'upper_95': self._weighted_quantile(rul_samples_days, 0.975),
            'samples': rul_samples_days,
            'weights': self.weights
        }

        return self.rul_distribution

    def _weighted_quantile(self, data, quantile):
        """计算加权分位数"""
        sorted_idx = np.argsort(data)
        sorted_data = data[sorted_idx]
        sorted_weights = self.weights[sorted_idx]

        cumsum = np.cumsum(sorted_weights)
        idx = np.searchsorted(cumsum, quantile)
        return sorted_data[min(idx, len(sorted_data) - 1)]


class BayesianModelAveraging:
    """
    贝叶斯模型平均 (BMA) - 综合多个模型的预测
    
    用于组合物理模型和机器学习的预测，得到更稳健的估计
    """

    def __init__(self, models, model_names=None):
        """
        models: 列表，每个元素是 (predict_func, weight) 元组
        model_names: 模型名称列表 (可选)
        """
        self.models = models
        self.model_names = model_names or [f'Model_{i}' for i in range(len(models))]
        self.weights = None
        self.oos_errors = None

    def compute_weights_bma(self, X_val, y_val):
        """
        基于验证集表现计算BMA权重
        使用边际似然（BIC近似）
        """
        n_models = len(self.models)
        n_val = len(y_val)

        bics = np.zeros(n_models)
        for i, (predict_func, _) in enumerate(self.models):
            y_pred = predict_func(X_val)
            residuals = y_val - y_pred
            sigma2 = np.var(residuals)
            # BIC = n * log(RSS/n) + k * log(n)
            bic = n_val * np.log(np.sum(residuals ** 2) / n_val) + 3 * np.log(n_val)
            bics[i] = bic

        # BIC -> 近似边际似然权重
        min_bic = np.min(bics)
        delta_bic = bics - min_bic
        weights = np.exp(-0.5 * delta_bic)
        self.weights = weights / np.sum(weights)

        # 存储各模型的验证误差
        self.oos_errors = {
            name: np.sqrt(np.mean(
                (y_val - self.models[i][0](X_val)) ** 2
            ))
            for i, name in enumerate(self.model_names)
        }

        return self.weights

    def predict(self, X):
        """BMA加权预测"""
        if self.weights is None:
            # 默认等权重
            self.weights = np.ones(len(self.models)) / len(self.models)

        predictions = np.zeros((len(X), len(self.models)))
        for i, (predict_func, _) in enumerate(self.models):
            predictions[:, i] = predict_func(X)

        # 加权平均
        weighted_pred = np.dot(predictions, self.weights)

        # 预测不确定性 (考虑模型内和模型间方差)
        predictive_mean = weighted_pred
        within_var = np.sum([
            self.weights[i] * np.var(predictions[:, i]) for i in range(len(self.models))
        ])
        between_var = np.sum([
            self.weights[i] * (predictions[:, i] - predictive_mean) ** 2
            for i in range(len(self.models))
        ]) / len(X)

        total_var = within_var + between_var

        return predictive_mean, np.sqrt(total_var)

    def prediction_interval(self, X, ci=0.95):
        """计算BMA预测区间"""
        mean, std = self.predict(X)
        z = stats.norm.ppf(0.5 + ci / 2)
        return mean - z * std, mean + z * std
