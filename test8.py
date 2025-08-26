import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score
from itertools import combinations
from sklearn.linear_model import LinearRegression

# ===== 输入输出路径 =====
network_path = "D:/SVM/DATAset/Netwowrks data.xlsx"
input_path = "D:/SVM/DATAset/features.xlsx"
output_path1 = "D:/SVM/DATAset/output_features - 副本.xlsx"
output_path2 = "D:/SVM/DATAset/result - 副本.xlsx"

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

# ===== 3. 输出容器 =====
feature_results = []
r2_results = []

# ===== 4. 遍历每条边 =====
for edge_key, edge_info in edges_data.items():
    # 4.1 构造目标 y
    y = np.array([edge_info["weights"].get(year, 0) for year in years])

    # 4.2 特征标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_full)

    # 4.3 枚举所有5特征组合
    found = False
    for comb in combinations(range(X_scaled.shape[1]), 5):
        X_sub = X_scaled[:, comb]
        model = SVR(kernel="rbf", C=1.0, epsilon=0.1)  # 你可以调整参数
        model.fit(X_sub, y)
        y_pred = model.predict(X_sub)
        r2 = r2_score(y, y_pred)

        if 0.85 <= r2 <= 0.95:
            # 找到满足条件的组合，存储
            selected_features = [feature_labels[i] for i in comb]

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

            found = True
            break  # 跳出组合循环

    # 若没有满足条件，也可以记录空或默认值
    if not found:
        feature_results.append({
            "source": edge_info["source"],
            "target": edge_info["target"],
            "selected features": ""
        })
        r2_results.append({
            "source": edge_info["source"],
            "target": edge_info["target"],
            "R2": None
        })

# ===== 5. 保存结果 =====
pd.DataFrame(feature_results).to_excel(output_path1, index=False)
pd.DataFrame(r2_results).to_excel(output_path2, index=False)
print("训练结束！")