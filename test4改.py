import pandas as pd
from models.FeatureScreening import feature_selection_shap

# ========= Part 1: 构建 edges_list ========= #
edges_data = {}
years = list(range(2010, 2021))

for year in years:
    df = pd.read_excel("D:/SVM/DATAset/Netwowrks data.xlsx", 
                       sheet_name=str(year), skiprows=2, index_col=0)
    for source in df.index:
        for target in df.columns:
            weight = df.loc[source, target]
            if pd.notna(weight) and weight != 0:
                edge_key = (source, target)
                if edge_key not in edges_data:
                    edges_data[edge_key] = {"source": source, "target": target, "weights": {}}
                edges_data[edge_key]["weights"][year] = weight

edges_list = list(edges_data.values())

# ========= Part 2: 特征选择（SHAP） ========= #
features_path = "D:/SVM/DATAset/features.xlsx"
features_df = pd.read_excel(features_path)  # ← 修改成 Excel
features_df = features_df.set_index("years")

results = []  # 存储最终结果
all_feature_scores = []  # 存储所有边的特征得分，方便额外分析

for edge in edges_list:
    weights_series = pd.Series(edge["weights"]).sort_index()
    common_years = features_df.index.intersection(weights_series.index)

    if len(common_years) == 0:
        continue  # 跳过无交集的边

    X = features_df.loc[common_years]
    y = weights_series.loc[common_years]

    selected_features, feature_scores = feature_selection_shap(
        X, y,
        task="regression",
        threshold=60,
        cv_splits=5,
        perm_repeats=5,
        shap_sample=1000,
        random_state=42
    )

    results.append({
        "source": edge["source"],
        "target": edge["target"],
        "selected_features": ", ".join(selected_features)  # 方便保存
    })

    # 保存特征分数展开形式
    scores_expanded = pd.DataFrame({
        "source": edge["source"],
        "target": edge["target"],
        "feature": list(feature_scores.keys()),
        "score": list(feature_scores.values())
    })
    all_feature_scores.append(scores_expanded)

# ========= Part 3: 保存结果到 Excel ========= #
results_df = pd.DataFrame(results)
all_scores_df = pd.concat(all_feature_scores, ignore_index=True)

output_path = "D:/SVM/DATAset/results.xlsx"
with pd.ExcelWriter(output_path) as writer:
    results_df.to_excel(writer, sheet_name="Selected Features", index=False)
    all_scores_df.to_excel(writer, sheet_name="Feature Scores", index=False)

print(f"结果已保存到 {output_path}")
