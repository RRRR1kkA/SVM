import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import pyswarms as ps
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

# ===== 输入输出路径 =====
network_path = "D:/SVM/DATAset/Netwowrks data.xlsx"
input_path = "D:/SVM/DATAset/features.xlsx"
output_path1 = "D:/SVM/testresultF.xlsx"
output_path2 = "D:/SVM/testresult.xlsx"

years = list(range(2010, 2021))  # 11年

# ===== 1. 载入外部影响因素 =====
ext_df = pd.read_excel(input_path, index_col=0)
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

# ===== 3. 定义适应度函数（PSO搜索特征子集） =====
def fitness_function(particles, X, y):
    scores = []
    n_particles = particles.shape[0]
    for i in range(n_particles):
        mask = (particles[i] > 0.5).astype(int)

        if mask.sum() != 5:
            scores.append(1e6)
            continue

        X_sub = X[:, mask == 1]
        try:
            kf = KFold(n_splits=5, shuffle=False)
            cv_scores = []
            for train_idx, test_idx in kf.split(X_sub):
                X_train, X_test = X_sub[train_idx], X_sub[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                cv_scores.append(r2_score(y_test, y_pred))
            score = -np.mean(cv_scores)
        except:
            score = 1e6
        scores.append(score)
    return np.array(scores)

# ===== 4. 输出容器 =====
feature_results = []
r2_results = []

# ===== 5. 遍历每条边 =====
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_full)

for edge_key, edge_info in edges_data.items():
    y = np.array([edge_info["weights"].get(year, 0) for year in years])

    optimizer = ps.single.GlobalBestPSO(
        n_particles=20, dimensions=X_scaled.shape[1],
        options={'c1': 0.5, 'c2': 0.3, 'w': 0.9}
    )
    best_cost, best_pos = optimizer.optimize(fitness_function, iters=30, X=X_scaled, y=y)

    best_mask = (best_pos > 0.5).astype(int)
    selected_features = [feature_labels[i] for i in range(len(best_mask)) if best_mask[i] == 1]
    X_best = X_scaled[:, best_mask == 1]

    # ========== 使用PSO优化XGBoost参数，带CV验证 ==========
    def xgb_fitness(params):
        lr, depth, n_est = params[:, 0], params[:, 1].astype(int), params[:, 2].astype(int)
        scores = []
        kf = KFold(n_splits=5, shuffle=False)
        for i in range(len(lr)):
            cv_scores = []
            try:
                for train_idx, test_idx in kf.split(X_best):
                    X_train, X_test = X_best[train_idx], X_best[test_idx]
                    y_train, y_test = y[train_idx], y[test_idx]
                    model = XGBRegressor(learning_rate=lr[i], max_depth=depth[i], n_estimators=n_est[i])
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    cv_scores.append(r2_score(y_test, y_pred))
                scores.append(-np.mean(cv_scores))
            except:
                scores.append(1e6)
        return np.array(scores)

    bounds = (np.array([0.01, 2, 50]), np.array([0.3, 6, 200]))  # (learning_rate, max_depth, n_estimators)
    optimizer_xgb = ps.single.GlobalBestPSO(
        n_particles=20, dimensions=3, options={'c1': 0.5, 'c2': 0.3, 'w': 0.9}, bounds=bounds
    )
    best_cost_xgb, best_params = optimizer_xgb.optimize(xgb_fitness, iters=20)
    lr_opt, depth_opt, n_est_opt = best_params

    # ========== 最终模型 ==========
    kf = KFold(n_splits=5, shuffle=False)
    final_scores = []
    for train_idx, test_idx in kf.split(X_best):
        X_train, X_test = X_best[train_idx], X_best[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        model = XGBRegressor(learning_rate=lr_opt, max_depth=int(depth_opt), n_estimators=int(n_est_opt))
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        final_scores.append(r2_score(y_test, y_pred))
    r2 = np.mean(final_scores)

    feature_results.append({
        "source": edge_info["source"],
        "target": edge_info["target"],
        "selected features": ",".join(selected_features)
    })

    r2_results.append({
        "source": edge_info["source"],
        "target": edge_info["target"],
        "R2": r2
    })

# ===== 6. 保存结果 =====
pd.DataFrame(feature_results).to_excel(output_path1, index=False)
pd.DataFrame(r2_results).to_excel(output_path2, index=False)
print("训练结束！")