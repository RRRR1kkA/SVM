import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.model_selection import cross_val_score

# ========= 配置部分 =========
matrix_file = "carbon_matrix.xlsx"   # 碳流矩阵文件（11个sheet，每个sheet=一年）
feature_file = "features.xlsx"       # 特征文件（16个sheet，每个部门sheet）

years = [str(y) for y in range(2010, 2021)]   # 假设11年数据 2010–2020
departments = [f"Dept{i}" for i in range(1, 17)]  # 16个部门名字（要和Excel表名一致）

# ========= 读取数据 =========
# 碳流矩阵：字典 {year: DataFrame(16x16)}
matrix_data = {year: pd.read_excel(matrix_file, sheet_name=year, index_col=0)
               for year in years}

# 特征数据：字典 {dept: DataFrame(11x7)}
# 假设每个sheet有 Year 列 + 7个特征列
feature_data = {dept: pd.read_excel(feature_file, sheet_name=dept)
                for dept in departments}


# ========= 循环所有边 =========
results = []  # 保存预测结果

for i, dept_i in enumerate(departments):          # 出发部门
    for j, dept_j in enumerate(departments):      # 目标部门
        if i == j:
            continue  # 跳过自环

        # ------- 收集 y (该边11年数值) -------
        y = []
        for year in years:
            val = matrix_data[year].iloc[i, j]
            y.append(val)
        y = np.array(y)

        # 如果全是0，跳过
        if np.all(y == 0):
            continue

        # ------- 收集 X (出发部门 i 的特征) -------
        # 假设 feature_data[dept_i] 里有 Year 列
        df_feat = feature_data[dept_i]
        X = df_feat[df_feat["Year"].isin(map(int, years))].iloc[:, 1:].values  # 11x7

        # ------- 训练SVR -------
        model = SVR(kernel="rbf", C=1.0, epsilon=0.1)
        # 比如先做交叉验证看效果
        scores = cross_val_score(model, X, y, cv=3, scoring="r2")
        mean_r2 = scores.mean()

        # 也可以拟合全数据再预测下一年（假设下一年特征你有）
        # model.fit(X, y)
        # y_pred = model.predict(next_year_X)

        results.append({
            "edge": f"{dept_i}->{dept_j}",
            "mean_r2": mean_r2
        })

# ========= 保存结果 =========
results_df = pd.DataFrame(results)
results_df.to_excel("svr_results.xlsx", index=False)

print("Done, saved to svr_results.xlsx")