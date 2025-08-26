import pandas as pd
from models.FeatureScreening import feature_selection_shap

# 用于存储所有边（同一条边包含多个年份的 weight）
edges_data = {}

# 需要处理的年份范围
years = list(range(2010, 2021))

# 遍历所有年份对应的 sheet
for year in years:
    # 读取对应年份的矩阵
    df = pd.read_excel("D:/SVM/DATAset/Netwowrks data.xlsx", sheet_name=str(year), skiprows=2, index_col=0)

    # 遍历矩阵中的每个单元格
    for source in df.index:
        for target in df.columns:
            weight = df.loc[source, target]

            # 只保留非0边
            if pd.notna(weight) and weight != 0:
                edge_key = (source, target)

                if edge_key not in edges_data:
                    edges_data[edge_key] = {"source": source, "target": target, "weights": {}}
                
                # 按年份存储该边的 weight
                edges_data[edge_key]["weights"][year] = weight

# 转换为 list 形式，方便后续处理
edges_list = list(edges_data.values())
print(edges_data)

# edges_list 结构示例：
# [{"source": "农业", "target": "制造业", "weights": {2010: 12.3, 2011: 15.2, ...}}, ...]

#特征选择模块

# 假设 edges_list 已经准备好，每一条边有完整的年份-权重序列
# edges_list = [{"source": "农业", "target": "制造业", "weights": {2010: 12.3, 2011: 15.2, ...}}, ...]

# 读取外部特征集（CSV），第一列为年份，其余列为特征
features_path = "D:/SVM/DATAset/features fianl.xlsx"
features_df = pd.read_csv(features_path)
features_df = features_df.set_index("years")  # 把 years 作为索引

# 用于存储每条边的最佳特征结果
results = []

# 遍历 edges_list 中的所有边
for edge in edges_list:
    weights_series = pd.Series(edge["weights"]).sort_index()  # 边的时间序列

    # 对齐年份
    common_years = features_df.index.intersection(weights_series.index)
    X = features_df.loc[common_years]
    y = weights_series.loc[common_years]

    if len(common_years) == 0:
        continue  # 如果没有共同年份则跳过

    # 调用 shap 特征选择方法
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
        "selected_features": selected_features,
        "feature_scores": feature_scores
    })

# results 包含所有边的最佳特征选择结果
# 每个元素示例:
# {"source": "农业", "target": "制造业", "selected_features": [...], "feature_scores": {...}}

# 转换为 DataFrame，便于保存和分析
results_df = pd.DataFrame(results)
results_df.to_csv("edges_feature_selection_results.csv", index=False)

