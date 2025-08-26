import shap
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV


def feature_selection_shap(X, y, task="regression",threshold=60,cv_splits=2,shap_sample=1000, random_state=42):          # 计算 SHAP 的样本上限# 特征筛选阈值 (0-100)

    """
    使用 SHAP 进行特征选择与重要性分析
    ----------
    X : pd.DataFrame
        特征矩阵
    y : pd.Series
        标签
    task : str
        "regression" 或 "classification"
    threshold : float
        筛选的特征重要性百分位阈值（0-100）
    cv_splits : int
        KFold 交叉验证次数
    perm_repeats : int
        重复计算稳定性（降低随机性）
    shap_sample : int
        采样计算 shap 值的数据量
    random_state : int
        随机种子
    """

    # 1. 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

    # 2. 选择模型
    if task == "regression":
        model = RandomForestRegressor(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1
        )
    elif task == "classification":
        model = RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1
        )
    else:
        raise ValueError("task must be 'regression' or 'classification'")

    # 3. 交叉验证 + SHAP
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    feature_importances = pd.Series(0, index=X.columns, dtype=float)

    for train_idx, test_idx in kf.split(X_scaled):
        X_train, y_train = X_scaled.iloc[train_idx], y.iloc[train_idx]
        model.fit(X_train, y_train)

        # SHAP 值计算
        explainer = shap.TreeExplainer(model)
        X_sample = X_train.sample(min(shap_sample, len(X_train)), random_state=random_state)
        shap_values = explainer.shap_values(X_sample)

        if task == "regression":
            shap_importance = np.abs(shap_values).mean(axis=0)
        else:
            # 分类时 shap_values 是 list，每个类别一份
            shap_importance = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)

        feature_importances += pd.Series(shap_importance, index=X.columns)

    # 平均重要性
    feature_importances /= cv_splits

    # 归一化到 0-100 分（避免除零）
    if feature_importances.max() == 0:
       scores = pd.Series(0, index=feature_importances.index)
    else:
       scores = 100 * feature_importances / feature_importances.max()

    # 筛选特征
    selected_features = scores[scores >= threshold].index.tolist()

    return selected_features, scores.to_dict()


def feature_selection_permutation(
    X, y,
    task="regression",
    threshold=60,
    cv_splits=3,
    n_repeats=10,
    random_state=42
):
    """
    使用置换重要性进行特征选择（适合小样本）
    ----------
    X : pd.DataFrame
        特征矩阵
    y : pd.Series
        标签
    task : str
        "regression" 或 "classification"
    threshold : float
        筛选的特征重要性百分位阈值（0-100）
    cv_splits : int
        KFold 交叉验证次数
    n_repeats : int
        每个特征置换的重复次数
    random_state : int
        随机种子
    """

    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

    # 模型选择
    if task == "regression":
        model = RandomForestRegressor(
            n_estimators=200, random_state=random_state, n_jobs=-1
        )
    elif task == "classification":
        model = RandomForestClassifier(
            n_estimators=200, random_state=random_state, n_jobs=-1
        )
    else:
        raise ValueError("task must be 'regression' or 'classification'")

    # K 折交叉验证 + 置换重要性
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    feature_importances = pd.Series(0, index=X.columns, dtype=float)

    for train_idx, test_idx in kf.split(X_scaled):
        X_train, X_test = X_scaled.iloc[train_idx], X_scaled.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)
        perm = permutation_importance(
            model, X_test, y_test, 
            n_repeats=n_repeats, 
            random_state=random_state, 
            n_jobs=-1
        )
        feature_importances += pd.Series(perm.importances_mean, index=X.columns)

    # 平均结果
    feature_importances /= cv_splits

    # 归一化到 0-100
    if feature_importances.max() == 0:
        scores = pd.Series(0, index=feature_importances.index)
    else:
        scores = 100 * feature_importances / feature_importances.max()

    # 选出大于阈值的特征
    selected_features = scores[scores >= threshold].index.tolist()

    return selected_features, scores.to_dict()

# ================= 特征重要性分析函数（适合小样本） ================= #
def feature_importance_smallset(X, y, alpha_list=None):
    """
    使用 LassoCV 进行特征选择，适合小样本数据 (例如 11 行)。
    返回: 选中的特征 和 每个特征的重要性得分。
    """
    if alpha_list is None:
       alpha_list = np.logspace(-3, 1, 20)  # 一系列候选正则化参数

    model = LassoCV(alphas=alpha_list, cv=5, random_state=42)
    model.fit(X, y)

    # 系数作为特征重要性
    importance = np.abs(model.coef_)
    feature_scores = dict(zip(X.columns, importance))

    # 选出非零系数的特征
    selected_features = [f for f, score in feature_scores.items() if score > 1e-6]

    return selected_features, feature_scores

