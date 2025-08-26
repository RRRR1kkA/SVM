import pandas as pd
import numpy as np
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score
import pyswarms as ps  # 粒子群优化库
import shap
from xgboost import XGBRegressor

# ===== 输入输出路径 =====
network_path = "D:/SVM/DATAset/Netwowrks data.xlsx"
input_path = "D:/SVM/DATAset/features.xlsx"
output_path1 = "D:/SVM/DATAset/output_features.xlsx"
output_path2 = "D:/SVM/DATAset/result.xlsx"

years = list(range(2010, 2021))

# ===== 1. 载入外部影响因素 =====
ext_df = pd.read_excel(input_path, index_col=0)  # index=年份
ext_df = ext_df.loc[years]  # 对齐年份
X_full = ext_df.values
feature_labels = list(ext_df.columns)

# ===== 2. 载入网络边数据 =====
edges_data = {}
for year in years:
    df = pd.read_excel(network_path, sheet_name=str(year), skiprows=2, index_col=0)
    for source in df.index:
        for target in df.columns:
            weight = df.loc[source, target]
            if pd.notna(weight) and weight != 0:
                edge_key = (source, target)
                if edge_key not in edges_data:
                    edges_data[edge_key] = {"source": source, "target": target, "weights": {}}
                edges_data[edge_key]["weights"][year] = weight

# ===== 输出结果容器 =====
feature_results = []
r2_results = []

# ===== 3. 遍历每条边 =====
for edge_key, edge_info in edges_data.items():
    y = [edge_info["weights"].get(year, 0) for year in years]
    y = np.array(y)

    # 3.1 特征重要性 (SHAP)
    model = XGBRegressor(n_estimators=100, max_depth=3, random_state=0)
    model.fit(X_full, y)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_full)

    # 计算每个特征的平均绝对 SHAP 值
    mean_shap = np.abs(shap_values).mean(axis=0)
    feature_importance = sorted(
        zip(feature_labels, mean_shap),
        key=lambda x: x[1],
        reverse=True
    )

    # 选出高分特征（比如 top 5，可以调节）
    top_features = feature_importance[:5]
    selected_names = [f for f, s in top_features]
    selected_scores = [s for f, s in top_features]

    # 存储结果（包含特征名+分数）
    feature_results.append({
        "source": edge_info["source"],
        "target": edge_info["target"],
        "feature numbers": len(selected_names),
        "selected features": ",".join(selected_names),
        "scores": ",".join([f"{s:.4f}" for s in selected_scores])
    })

    if len(selected_names) == 0:
        continue

    # 3.2 高分特征数据
    X_selected = ext_df[selected_names].values

    # 3.3 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)

    # 3.4 定义PSO优化目标函数（保持不变）
    def svr_objective(params):
        n_particles = params.shape[0]
        scores = []
        for i in range(n_particles):
            C, epsilon, gamma = params[i]
            model = SVR(C=C, epsilon=epsilon, gamma=gamma)
            model.fit(X_scaled, y)
            y_pred = model.predict(X_scaled)
            r2 = r2_score(y, y_pred)
            scores.append(-r2)
        return np.array(scores)

    bounds = (np.array([0.1, 0.001, 0.001]),
              np.array([100, 1, 1]))

    optimizer = ps.single.GlobalBestPSO(
        n_particles=10, dimensions=3,
        options={'c1':0.5, 'c2':0.3, 'w':0.9},
        bounds=bounds
    )
    best_cost, best_pos = optimizer.optimize(svr_objective, iters=30)

    # 最优参数训练
    C, epsilon, gamma = best_pos
    svr = SVR(C=C, epsilon=epsilon, gamma=gamma)
    svr.fit(X_scaled, y)
    y_pred = svr.predict(X_scaled)
    r2 = r2_score(y, y_pred)

    r2_results.append({
        "source": edge_info["source"],
        "target": edge_info["target"],
        "R2": r2
    })

# ===== 4. 保存结果到Excel =====
pd.DataFrame(feature_results).to_excel(output_path1, index=False)
pd.DataFrame(r2_results).to_excel(output_path2, index=False)
