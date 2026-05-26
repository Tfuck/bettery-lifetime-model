"""
机器学习预测模型 v2 - 集成学习 + 不确定性量化 + 超参数优化
"""
import numpy as np
import warnings
from scipy import stats
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, StackingRegressor)
from sklearn.model_selection import (cross_val_score, KFold, RandomizedSearchCV,
                                     train_test_split)
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel
import joblib


class EnsemblePredictor:
    """
    集成预测器 - 多种算法融合 + 不确定性量化

    使用:
    1. 随机森林 (RF)
    2. 梯度提升树 (GBRT)
    3. 高斯过程回归 (GPR) 
    4. 神经网络 (MLP)
    5. Stacking集成
    """

    def __init__(self, use_gpr=True, use_nn=True, random_state=42):
        self.random_state = random_state
        self.use_gpr = use_gpr
        self.use_nn = use_nn
        self.scaler = StandardScaler()
        self.models = {}
        self.meta_model = None
        self.stack_model = None
        self.feature_names = ['Ea', 'alpha', '温度', '湿度', '光强', '厚度', '带隙']
        self.model_weights = None
        self.cv_scores = {}

    def generate_synthetic_data(self, n_samples=8000):
        """
        生成更真实、物理约束更强的合成数据

        新增特征:
        - 钙钛矿带隙 (1.4-1.8 eV)
        - 空穴传输层厚度 (100-500 nm)
        - 电子传输层厚度 (50-200 nm)
        - 缺陷密度 (1e15-1e17 cm^-3)
        """
        np.random.seed(self.random_state)

        # 基础材料参数
        Ea = np.random.uniform(0.3, 1.2, n_samples)  # 活化能
        alpha = np.random.uniform(0.2, 0.8, n_samples)  # 光强指数
        bandgap = np.random.uniform(1.4, 1.8, n_samples)  # 带隙

        # 环境参数
        temp = np.random.uniform(25, 85, n_samples)  # 温度
        humidity = np.random.uniform(20, 90, n_samples)  # 湿度
        irradiance = np.random.uniform(0.3, 1.5, n_samples)  # 光强

        # 器件结构参数
        htl_thickness = np.random.uniform(100, 500, n_samples)  # 空穴传输层
        etl_thickness = np.random.uniform(50, 200, n_samples)  # 电子传输层
        defect_density = np.random.uniform(1e15, 1e17, n_samples)  # 缺陷密度

        X = np.column_stack([Ea, alpha, temp, humidity, irradiance,
                             htl_thickness, etl_thickness, bandgap, defect_density])

        # ======== 物理约束的T80生成 ========
        kB = 8.617e-5
        temp_K = temp + 273.15
        T_ref = 55 + 273.15

        # 核心Arrhenius退化
        k_arrhenius = np.exp(-Ea / kB * (1 / temp_K - 1 / T_ref))

        # 光强效应 (含非线性项)
        light_effect = irradiance ** alpha * (1 + 0.1 * irradiance * (1 - alpha))

        # 湿度效应 (指数+阈值)
        humidity_effect = 1 + 0.02 * (humidity - 50) + 0.0005 * (humidity - 50) ** 2
        # 高湿度(>70%)加速效应更强
        high_humidity = humidity > 70
        humidity_effect[high_humidity] *= (1 + 0.3 * (humidity[high_humidity] - 70) / 30)

        # 器件结构效应
        htl_factor = 1 + 0.002 * (htl_thickness - 300) / 200
        etl_factor = 1 + 0.001 * (etl_thickness - 125) / 75
        defect_factor = 1 + 0.5 * np.log10(defect_density / 1e16)

        # 带隙效应 (最优约1.55-1.65 eV)
        bg_optimum = 1.6
        bandgap_factor = 1 + 0.8 * (bandgap - bg_optimum) ** 2

        # 综合退化速率 (量纲归一化)
        k_combined = (1e-5 * k_arrhenius * light_effect * humidity_effect
                      * htl_factor * etl_factor * defect_factor * bandgap_factor)

        # T80寿命 (天)
        T80 = -np.log(0.8) / k_combined / 24

        # 添加异方差噪声 (寿命越长，相对误差越大)
        noise_std = 0.08 + 0.05 * (T80 / np.mean(T80))
        T80 = T80 * (1 + np.random.normal(0, noise_std, n_samples))
        T80 = np.maximum(T80, 5)  # 最小5天
        T80 = np.minimum(T80, 8000)  # 最大8000天

        # 更新特征名称
        self.feature_names = ['Ea', 'alpha', '温度', '湿度', '光强',
                              '空穴传输层厚度', '电子传输层厚度', '带隙', '缺陷密度']

        return X, T80

    def train(self, X, y, cv_folds=5, tune_hyperparams=False):
        """
        训练集成模型

        X: 特征矩阵
        y: 目标值 (T80天数)
        cv_folds: 交叉验证折数
        tune_hyperparams: 是否进行超参数调优
        """
        print("训练集成预测模型...")
        print(f"数据规模: {X.shape[0]} 样本, {X.shape[1]} 特征")

        # 标准化
        X_scaled = self.scaler.fit_transform(X)

        # 分割验证集
        X_train, X_val, y_train, y_val = train_test_split(
            X_scaled, y, test_size=0.15, random_state=self.random_state
        )

        # ===== 1. 随机森林 =====
        print("\n[1/5] 训练随机森林...")
        rf_params = {
            'n_estimators': 300,
            'max_depth': 18,
            'min_samples_leaf': 3,
            'min_samples_split': 5,
            'max_features': 'sqrt',
            'random_state': self.random_state,
            'n_jobs': -1
        }

        if tune_hyperparams:
            rf_params = self._tune_random_forest(X_train, y_train)

        rf = RandomForestRegressor(**rf_params)
        rf.fit(X_train, y_train)
        self.models['RandomForest'] = rf

        # ===== 2. 梯度提升 =====
        print("[2/5] 训练梯度提升...")
        gb = HistGradientBoostingRegressor(
            max_iter=400,
            max_depth=8,
            learning_rate=0.05,
            min_samples_leaf=10,
            l2_regularization=0.1,
            random_state=self.random_state,
            early_stopping=True,
            scoring='loss'
        )
        gb.fit(X_train, y_train)
        self.models['GradientBoosting'] = gb

        # ===== 3. 高斯过程回归 =====
        if self.use_gpr:
            print("[3/5] 训练高斯过程回归 (提供不确定性估计)...")
            try:
                # Matern核 + 白噪声
                kernel = (ConstantKernel(1.0) *
                          Matern(length_scale=1.0, nu=2.5) +
                          WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 10)))

                gpr = GaussianProcessRegressor(
                    kernel=kernel,
                    n_restarts_optimizer=3,
                    random_state=self.random_state,
                    normalize_y=True,
                    alpha=0.0  # 噪声由WhiteKernel处理
                )

                # 由于GPR计算量O(n^3)，对大数据集使用子采样
                if len(X_train) > 1500:
                    idx = np.random.choice(len(X_train), 1500, replace=False)
                    gpr.fit(X_train[idx], y_train[idx])
                else:
                    gpr.fit(X_train, y_train)

                self.models['GPR'] = gpr
                print(f"  GPR核: {gpr.kernel_}")
            except Exception as e:
                print(f"  GPR训练失败: {e}")
                self.use_gpr = False

        # ===== 4. 神经网络 =====
        if self.use_nn:
            print("[4/5] 训练神经网络 (MLP)...")
            try:
                mlp = MLPRegressor(
                    hidden_layer_sizes=(128, 64, 32),
                    activation='relu',
                    solver='adam',
                    alpha=0.001,
                    batch_size=32,
                    learning_rate='adaptive',
                    max_iter=500,
                    early_stopping=True,
                    validation_fraction=0.1,
                    random_state=self.random_state,
                    verbose=False
                )
                mlp.fit(X_train, y_train)
                self.models['MLP'] = mlp
            except Exception as e:
                print(f"  MLP训练失败: {e}")
                self.use_nn = False

        # ===== 5. Stacking集成 =====
        print("[5/5] 训练Stacking集成模型...")
        estimators = [('rf', rf), ('gb', gb)]
        if self.use_gpr and 'GPR' in self.models:
            estimators.append(('gpr', self.models['GPR']))
        if self.use_nn and 'MLP' in self.models:
            estimators.append(('mlp', self.models['MLP']))

        # 使用岭回归作为元学习器
        from sklearn.linear_model import RidgeCV
        meta_learner = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0])

        self.stack_model = StackingRegressor(
            estimators=estimators,
            final_estimator=meta_learner,
            cv=min(cv_folds, 5),
            n_jobs=-1
        )
        self.stack_model.fit(X_train, y_train)

        # ===== 交叉验证评估 =====
        print("\n交叉验证评估:")
        kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        for name, model in self.models.items():
            try:
                scores = cross_val_score(model, X_scaled, y, cv=kfold,
                                         scoring='r2', n_jobs=-1)
                self.cv_scores[name] = {
                    'mean': scores.mean(),
                    'std': scores.std(),
                    'scores': scores
                }
                print(f"  {name}: R^2 = {scores.mean():.4f} ± {scores.std():.4f}")
            except Exception:
                pass

        # Stacking CV评估
        try:
            stack_scores = cross_val_score(self.stack_model, X_scaled, y,
                                            cv=kfold, scoring='r2', n_jobs=-1)
            self.cv_scores['Stacking'] = {
                'mean': stack_scores.mean(),
                'std': stack_scores.std(),
                'scores': stack_scores
            }
            print(f"  Stacking: R^2 = {stack_scores.mean():.4f} ± {stack_scores.std():.4f}")
        except Exception:
            pass

        # 输出最终指标
        y_pred_stack = self.stack_model.predict(X_val)
        r2 = r2_score(y_val, y_pred_stack)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred_stack))
        mae = mean_absolute_error(y_val, y_pred_stack)
        mape = np.mean(np.abs((y_val - y_pred_stack) / y_val)) * 100

        print(f"\n验证集性能 (Stacking):")
        print(f"  R^2: {r2:.4f}")
        print(f"  RMSE: {rmse:.1f} 天")
        print(f"  MAE: {mae:.1f} 天")
        print(f"  MAPE: {mape:.1f}%")

        return {
            'r2': r2,
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
            'cv_scores': self.cv_scores
        }

    def predict(self, X, return_std=False, method='stacking'):
        """
        预测T80寿命，返回点估计和不确定性

        X: 输入特征
        return_std: 是否返回标准差
        method: 'stacking', 'weighted', 或单个模型名

        返回: (预测值, 标准差) 如果 return_std=True
        """
        X_scaled = self.scaler.transform(X)

        if method == 'stacking' and self.stack_model is not None:
            y_pred = self.stack_model.predict(X_scaled)
        elif method == 'weighted':
            # 基于CV分数的加权平均
            y_pred = self._weighted_prediction(X_scaled)
        elif method in self.models:
            y_pred = self.models[method].predict(X_scaled)
        else:
            y_pred = self.stack_model.predict(X_scaled)

        if not return_std:
            return y_pred

        # 计算预测不确定性
        model_preds = []
        for name, model in self.models.items():
            try:
                pred = model.predict(X_scaled)
                model_preds.append(pred)
            except Exception:
                continue

        if len(model_preds) > 1:
            model_preds = np.column_stack(model_preds)
            # 模型间标准差 (epistemic uncertainty)
            epistemic_std = np.std(model_preds, axis=1)

            # 如果有GPR，利用其输出的不确定性
            aleatoric_std = np.zeros(len(X))
            if self.use_gpr and 'GPR' in self.models:
                try:
                    _, gpr_std = self.models['GPR'].predict(X_scaled, return_std=True)
                    aleatoric_std = gpr_std
                except Exception:
                    aleatoric_std = epistemic_std * 0.5
            else:
                # 用RF的袋外预测方差近似
                try:
                    rf_preds = np.array([
                        tree.predict(X_scaled)
                        for tree in self.models['RandomForest'].estimators_
                    ])
                    aleatoric_std = np.std(rf_preds, axis=0)
                except Exception:
                    aleatoric_std = epistemic_std * 0.5

            total_std = np.sqrt(epistemic_std ** 2 + aleatoric_std ** 2)
        else:
            total_std = np.zeros(len(X))

        return y_pred, total_std

    def predict_interval(self, X, ci=0.95):
        """计算预测区间"""
        y_pred, y_std = self.predict(X, return_std=True)
        z = stats.norm.ppf(0.5 + ci / 2)
        lower = y_pred - z * y_std
        upper = y_pred + z * y_std
        return y_pred, lower, upper

    def _weighted_prediction(self, X_scaled):
        """基于CV分数的加权预测"""
        weights = {}
        for name in self.models:
            if name in self.cv_scores:
                w = max(0, self.cv_scores[name]['mean'])
                weights[name] = w

        if not weights or sum(weights.values()) == 0:
            return self.models[list(self.models.keys())[0]].predict(X_scaled)

        total_w = sum(weights.values())
        y_pred = np.zeros(X_scaled.shape[0])
        for name, w in weights.items():
            y_pred += w / total_w * self.models[name].predict(X_scaled)
        return y_pred

    def _tune_random_forest(self, X_train, y_train):
        """随机森林超参数调优"""
        print("  超参数调优中...")
        param_dist = {
            'n_estimators': [100, 200, 300, 500],
            'max_depth': [10, 15, 20, None],
            'min_samples_leaf': [1, 2, 5, 10],
            'min_samples_split': [2, 5, 10],
            'max_features': ['sqrt', 'log2', None]
        }

        rf_base = RandomForestRegressor(random_state=self.random_state, n_jobs=-1)
        rf_search = RandomizedSearchCV(
            rf_base, param_dist, n_iter=20, cv=3,
            scoring='neg_mean_squared_error', random_state=self.random_state,
            n_jobs=-1, verbose=0
        )
        rf_search.fit(X_train, y_train)
        print(f"  最佳参数: {rf_search.best_params_}")
        return rf_search.best_params_

    def feature_importance(self, method='permutation'):
        """综合特征重要性"""
        if method == 'permutation' and hasattr(self, 'stack_model'):
            # 使用排列重要性 (更可靠)
            if self.stack_model is not None and hasattr(self.stack_model, 'estimators_'):
                return self._permutation_importance()
        elif method == 'rf' and 'RandomForest' in self.models:
            importance = self.models['RandomForest'].feature_importances_
            return dict(zip(self.feature_names, importance))

        # 默认使用RF
        if 'RandomForest' in self.models:
            importance = self.models['RandomForest'].feature_importances_
            return dict(zip(self.feature_names, importance))
        return None

    def _permutation_importance(self, X_val=None, y_val=None, n_repeats=10):
        """排列重要性"""
        if X_val is None or y_val is None:
            return None

        from sklearn.inspection import permutation_importance

        result = permutation_importance(
            self.stack_model, X_val, y_val,
            n_repeats=n_repeats, random_state=self.random_state,
            n_jobs=-1
        )

        return dict(zip(self.feature_names, result.importances_mean))

    def partial_dependence(self, X, feature_idx, grid_points=30):
        """计算部分依赖图"""
        X_scaled = self.scaler.transform(X)
        grid = np.linspace(
            X_scaled[:, feature_idx].min(),
            X_scaled[:, feature_idx].max(),
            grid_points
        )

        pd_values = np.zeros(grid_points)
        for i, val in enumerate(grid):
            X_temp = X_scaled.copy()
            X_temp[:, feature_idx] = val
            pd_values[i] = np.mean(self.stack_model.predict(X_temp))

        return grid, pd_values

    def save(self, filepath='ensemble_model.pkl'):
        """保存模型"""
        joblib.dump({
            'models': self.models,
            'stack_model': self.stack_model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'use_gpr': self.use_gpr,
            'use_nn': self.use_nn,
            'cv_scores': self.cv_scores
        }, filepath)
        print(f"模型已保存: {filepath}")

    def load(self, filepath='ensemble_model.pkl'):
        """加载模型"""
        data = joblib.load(filepath)
        self.models = data['models']
        self.stack_model = data['stack_model']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.use_gpr = data['use_gpr']
        self.use_nn = data['use_nn']
        self.cv_scores = data['cv_scores']
        print(f"模型已加载: {filepath}")
