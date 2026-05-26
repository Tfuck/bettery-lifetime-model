"""
主程序 - 钙钛矿电池剩余寿命参数估计
"""
import numpy as np
import matplotlib.pyplot as plt

# 导入自定义模块
from physical_model_v2 import AdvancedDegradationModel
from ml_model_v2 import EnsemblePredictor
from mcmc_v2 import AdaptiveMCMC
# 设置中文字体（避免乱码）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def main():
    print("=" * 60)
    print("钙钛矿电池剩余寿命参数估计系统")
    print("=" * 60)

    # ==================== 第一部分：物理模型 ====================
    print("\n[第一部分] 物理退化模型分析")
    print("-" * 40)

    # 初始化模型（可修改参数适配您的材料）
    model = AdvancedDegradationModel(Ea=0.65, alpha=0.45, A=1.05e-5)

    # 计算不同温度下的T80
    print("\n不同温度下的T80/T90预测:")
    print(f"{'温度':<8} {'T80 (天)':<12} {'T90 (天)':<12} {'加速因子(vs 65°C)':<20}")
    print("-" * 55)

    for temp in [25, 45, 65, 85]:
        t80 = model.t80_days(temp)
        t90 = model.t90_days(temp)
        af = model.acceleration_factor({'temp_c': 65}, {'temp_c': temp})
        print(f"{temp}°C{'':<5} {t80:<12.0f} {t90:<12.0f} {af:<20.2f}")

    # 绘制退化曲线
    plt.figure(figsize=(14, 4))
    plt.subplot(1, 3, 1)
    time_hours = np.linspace(0, 5000, 200)
    for temp in [25, 45, 65, 85]:
        eff = model.efficiency(time_hours, temp)
        plt.plot(time_hours / 24, eff, label=f'{temp}°C', linewidth=2)
    plt.axhline(y=80, color='r', linestyle='--', alpha=0.7, label='T80阈值')
    plt.xlabel('时间 (天)')
    plt.ylabel('效率 (%)')
    plt.title('不同温度下的退化曲线')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # ==================== 第二部分：机器学习预测 ====================
    print("\n[第二部分] 机器学习寿命预测")
    print("-" * 40)

    ml = EnsemblePredictor(use_gpr=False, use_nn=False)

    # 生成训练数据（有真实数据后替换为 ml.load_real_data('your_data.csv')）
    print("生成合成训练数据...")
    X_train, y_train = ml.generate_synthetic_data(2000)

    # 训练模型
    metrics = ml.train(X_train, y_train)

    # 特征重要性
    importance = ml.feature_importance(method='rf')

    # 测试预测
    print("\n测试样本预测:")
    # [Ea, alpha, 温度, 湿度, 光强, HTL厚度, ETL厚度, 带隙, 缺陷密度]
    test_samples = np.array([
        [0.65, 0.45, 65, 50, 1.0, 300, 125, 1.6, 1e16],  # 标准材料
        [0.80, 0.30, 45, 30, 0.8, 350, 150, 1.7, 5e15],  # 高稳定材料
        [0.40, 0.60, 85, 80, 1.2, 250, 100, 1.5, 5e16],  # 低稳定材料
    ])

    predictions = ml.predict(test_samples)
    print(f"  标准材料 T80: {predictions[0]:.0f} 天 ({predictions[0] / 30:.1f} 个月)")
    print(f"  高稳定材料 T80: {predictions[1]:.0f} 天 ({predictions[1] / 30:.1f} 个月)")
    print(f"  低稳定材料 T80: {predictions[2]:.0f} 天 ({predictions[2] / 30:.1f} 个月)")

    # 特征重要性可视化
    plt.subplot(1, 3, 2)
    if importance:
        features = list(importance.keys())
        values = list(importance.values())
        plt.barh(features, values)
        plt.xlabel('重要性')
        plt.title('特征重要性 (随机森林)')
        plt.gca().invert_yaxis()

    # ==================== 第三部分：不确定性量化 ====================
    print("\n[第三部分] 不确定性量化")
    print("-" * 40)

    # 定义退化模型函数（用于MCMC）
    def simple_degradation_model(X, params):
        Ea, alpha, logA = params
        A = np.exp(logA)
        temp_k = X[:, 0] + 273.15
        kB = 8.617e-5
        k = A * np.exp(-Ea / (kB * temp_k)) * (X[:, 1] ** alpha)
        return -np.log(0.8) / k / 24

    # 生成测试数据
    np.random.seed(42)
    X_test = np.random.rand(100, 2)
    X_test[:, 0] = 25 + 60 * X_test[:, 0]  # 温度
    X_test[:, 1] = 0.3 + 1.2 * X_test[:, 1]  # 光强

    true_params = [0.65, 0.45, np.log(1e5)]
    y_test = simple_degradation_model(X_test, true_params)
    y_test = y_test * (1 + np.random.normal(0, 0.1, len(y_test)))

    # MCMC采样
    mcmc = AdaptiveMCMC(simple_degradation_model, ['Ea', 'alpha', 'logA'])
    prior_ranges = {'Ea': (0.3, 1.2), 'alpha': (0.2, 0.8), 'logA': (9, 14)}

    print("运行MCMC采样 (5000次迭代)...")
    samples, info = mcmc.sample(X_test, y_test, prior_ranges,
                                n_iterations=20000, burn_in=5000, n_chains=4)

    # 手动计算后验统计量
    def posterior_summary(samples, param_names):
        summary = {}
        for i, name in enumerate(param_names):
            col = samples[:, i]
            summary[name] = {
                'mean': np.mean(col),
                'std': np.std(col),
                'median': np.median(col),
                'lower_95': np.percentile(col, 2.5),
                'upper_95': np.percentile(col, 97.5),
            }
        return summary

    summary = posterior_summary(samples, ['Ea', 'alpha', 'logA'])

    # 参数后验分布可视化
    plt.subplot(1, 3, 3)
    plt.hist(samples[:, 0], bins=30, density=True, alpha=0.7, edgecolor='black')
    plt.axvline(summary['Ea']['mean'], color='r', linestyle='--', label='后验均值')
    plt.axvline(true_params[0], color='g', linestyle='--', label='真实值')
    plt.xlabel('活化能 Ea (eV)')
    plt.ylabel('密度')
    plt.title('Ea 后验分布')
    plt.legend()
    r_hat_val = np.max(info['r_hat']) if info['r_hat'] is not None else float('nan')
    print(f'  R-hat (收敛诊断): {r_hat_val:.3f}')

    plt.tight_layout()
    plt.savefig('perovskite_analysis.png', dpi=150, bbox_inches='tight')
    print("\n图表已保存: perovskite_analysis.png")
    plt.show()

    # ==================== 第四部分：综合报告 ====================
    print("\n" + "=" * 60)
    print("综合报告")
    print("=" * 60)

    report = f"""
1. 物理模型参数
   - 活化能 Ea: {model.Ea} eV
   - 光强指数 α: {model.alpha}
   - 指前因子 A: {model.A:.2e}
   - 初始效率: {model.P0}%

2. 关键寿命预测 (65°C标准条件)
   - T80: {model.t80_days(65):.0f} 天 ({model.t80_days(65) / 30:.1f} 个月)
   - T90: {model.t90_days(65):.0f} 天 ({model.t90_days(65) / 30:.1f} 个月)

3. 机器学习模型性能
   - R^2: {metrics['r2']:.4f}
   - RMSE: {metrics['rmse']:.1f} 天

4. MCMC参数不确定性
   - Ea: {summary['Ea']['mean']:.3f} ± {summary['Ea']['std']:.3f} eV
   - alpha: {summary['alpha']['mean']:.3f} ± {summary['alpha']['std']:.3f}
   - logA: {summary['logA']['mean']:.2f} ± {summary['logA']['std']:.2f}
   - 95%置信区间 (Ea): [{summary['Ea']['lower_95']:.3f}, {summary['Ea']['upper_95']:.3f}]

5. 商业化建议
   - 85°C加速测试需至少 {model.time_to_threshold(80, 85) / 24:.0f} 天 (~{model.time_to_threshold(80, 85):.0f} 小时)
   - 推荐最低T80 > 500天 (约16个月) 用于商业化部署
"""

    print(report)

    # 保存报告
    with open('lifetime_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    print("报告已保存: lifetime_report.txt")


if __name__ == "__main__":
    main()