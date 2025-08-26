import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split, KFold, cross_val_score
import pyswarms as ps

# ===== 输入输出路径 =====
network_path = "D:/SVM/DATAset/Netwowrks data.xlsx"
input_path = "D:/SVM/DATAset/features.xlsx"
output_path1 = "D:/SVM/testresultF.xlsx"
output_path2 = "D:/SVM/testresult.xlsx"

years = list(range(2010, 2021))  # 11年

# ===== 1. 载入外部影响因素（标记为1，拟合模型改为GPR） =====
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

# ===== 3. 定义适应度函数（PSO搜索特征子集，使用GPR + CV） =====
def fitness_function(particles, X, y):
    scores = []
    n_particles = particles.shape[0]
    kf = KFold(n_splits=3, shuffle=True, random_state=42)  # 数据只有11行，选择3折交叉验证

    for i in range(n_particles):
        mask = (particles[i] > 0.5).astype(int)

        # 必须选择5个特征，否则罚分
        if mask.sum() != 5:
            scores.append(1e6)
            continue

        X_sub = X[:, mask==1]

        try:
            kernel = C(1.0) * RBF(length_scale=1.0)
            model = GaussianProcessRegressor(kernel=kernel, alpha=1e-2, normalize_y=True, random_state=42)
            cv_scores = cross_val_score(model, X_sub, y, cv=kf, scoring='r2')
            score = -np.mean(cv_scores)  # PSO最小化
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

    # 用最佳组合重新训练GPR并在测试集上评估
    X_best = X_scaled[:, best_mask==1]
    X_train, X_test, y_train, y_test = train_test_split(X_best, y, test_size=0.2, random_state=42)

    kernel = C(1.0) * RBF(length_scale=1.0)
    model = GaussianProcessRegressor(kernel=kernel, alpha=1e-2, normalize_y=True, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)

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
