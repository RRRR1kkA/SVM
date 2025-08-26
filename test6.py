import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score
import pyswarms as ps
from xgboost import XGBRegressor
import shap

# ===== 输入输出路径 =====
network_path = "D:/SVM/DATAset/chazhidata.xlsx"
input_path = "D:/SVM/DATAset/chazhifeatures.xlsx"
output_path1 = "D:/SVM/DATAset/output_chazhifeatures.xlsx"
output_path2 = "D:/SVM/DATAset/output_chazhiresult.xlsx"

# ===== 1. 设置月份索引 =====
years = pd.date_range(start="2010-01", end="2020-12", freq="MS").strftime("%Y-%m").tolist()  # ['2010-01', '2010-02', ..., '2020-12']

# ===== 2. 载入外部影响因素 =====
ext_df = pd.read_excel(input_path, index_col=0)
ext_df = ext_df.loc[years]  # 对齐时间索引
X_full = ext_df.values
feature_labels = list(ext_df.columns)

# ===== 3. 载入网络边数据 =====
edges_data = {}
for year in years:
    df = pd.read_excel(network_path, sheet_name=year, skiprows=2, index_col=0)
    for source in df.index:
        for target in df.columns:
            weight = df.loc[source, target]
            if pd.notna(weight) and weight != 0:
                edge_key = (source, target)
                if edge_key not in edges_data:
                    edges_data[edge_key] = {"source": source, "target": target, "weights": {}}
                edges_data[edge_key]["weights"][year] = weight

# ===== 4. 输出结果容器 =====
feature_results = []
r2_results = []

# ===== 5. 遍历每条边 =====
top_k = 5  # 可调整，选 top_k 个特征

for edge_key, edge_info in edges_data.items():
    # 5.1 构造目标 y
    y = [edge_info["weights"].get(year, 0) for year in years]
    y = np.array(y)

    # 5.2 特征选择 (SHAP)
    model = XGBRegressor(n_estimators=100, max_depth=3, random_state=0)
    model.fit(X_full, y)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_full)

    # 平均绝对 SHAP 值
    mean_shap = np.abs(shap_values).mean(axis=0)
    feature_importance = sorted(zip(feature_labels, mean_shap), key=lambda x: x[1], reverse=True)

    # top_k 特征
    top_features = feature_importance[:top_k]
    selected_names = [f for f, s in top_features]
    selected_scores = [s for f, s in top_features]

    # 存储结果
    feature_results.append({
        "source": edge_info["source"],
        "target": edge_info["target"],
        "feature numbers": len(selected_names),
        "selected features": ",".join(selected_names),
        "scores": ",".join([f"{s:.4f}" for s in selected_scores])
    })

    if len(selected_names) == 0:
        continue

    # 5.3 高分特征数据
    X_selected = ext_df[selected_names].values

    # 5.4 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)

    # 5.5 PSO 优化 SVR
    def svr_objective(params):
        n_particles = params.shape[0]
        scores = []
        for i in range(n_particles):
            C, epsilon, gamma = params[i]
            svr_model = SVR(C=C, epsilon=epsilon, gamma=gamma)
            svr_model.fit(X_scaled, y)
            y_pred = svr_model.predict(X_scaled)
            scores.append(-r2_score(y, y_pred))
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

# ===== 6. 保存结果 =====
pd.DataFrame(feature_results).to_excel(output_path1, index=False)
pd.DataFrame(r2_results).to_excel(output_path2, index=False)
print("训练结束")
