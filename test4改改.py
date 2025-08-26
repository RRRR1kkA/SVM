import pandas as pd
from models.FeatureScreening import feature_importance_smallset

# ========= 主流程：提取边 + 特征选择 ========= #
edges_data = {}
years = list(range(2010, 2021))

for year in years:
    df = pd.read_excel("D:/SVM/DATAset/Netwowrks data.xlsx", sheet_name=str(year), skiprows=2, index_col=0)
    for source in df.index:
        for target in df.columns:
            weight = df.loc[source, target]
            if pd.notna(weight) and weight != 0:
                edge_key = (source, target)
                if edge_key not in edges_data:
                    edges_data[edge_key] = {"source": source, "target": target, "weights": {}}
                edges_data[edge_key]["weights"][year] = weight

edges_list = list(edges_data.values())
print(edges_list)
# ========= 特征选择部分 ========= #
features_path = "D:/SVM/DATAset/features.xlsx"
features_df = pd.read_excel(features_path)
features_df = features_df.set_index("years")

results = []  # 存储最终结果
all_feature_scores = []  # 存储每条边的详细特征得分

for edge in edges_list:
    weights_series = pd.Series(edge["weights"]).sort_index()
    common_years = features_df.index.intersection(weights_series.index)

    if len(common_years) == 0:
        continue

    X = features_df.loc[common_years]
    y = weights_series.loc[common_years]
    '''print("1:",X)
    print("2:",y)
    print("X.shape:", X.shape, "y.shape:", y.shape)
    print("是否对齐:", all(X.index == y.index))
    print("X 每列缺失值数量:\n", X.isna().sum())
    print("y 缺失值数量:", y.isna().sum())
    '''
    selected_features, feature_scores = feature_importance_smallset(
    X, y,alpha_list=None
    )

    results.append({
        "source": edge["source"],
        "target": edge["target"],
        "selected_features": ", ".join(selected_features)
    })

    scores_expanded = pd.DataFrame({
        "source": edge["source"],
        "target": edge["target"],
        "feature": list(feature_scores.keys()),
        "score": list(feature_scores.values())
    })
    all_feature_scores.append(scores_expanded)

# ========= 保存结果到 Excel ========= #
print(results)
results_df = pd.DataFrame(results)
all_scores_df = pd.concat(all_feature_scores, ignore_index=True)

output_path = "D:/SVM/DATAset/features.xlsx"
with pd.ExcelWriter(output_path) as writer:
    results_df.to_excel(writer, sheet_name="Selected Features", index=False)
    all_scores_df.to_excel(writer, sheet_name="Feature Scores", index=False)

print(f"结果已保存到 {output_path}")
