import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# ===== 读取数据 =====
input_path = "D:/SVM/DATAset/result - 副本.xlsx"  
df = pd.read_excel(input_path)

# ===== 提取所有节点 =====
nodes = sorted(set(df["source"]).union(set(df["target"])))

# 初始化一个 R² 矩阵
matrix_r2 = pd.DataFrame(0.0, index=nodes, columns=nodes)

# 将 R² 值填入矩阵
for _, row in df.iterrows():
    matrix_r2.loc[row["source"], row["target"]] = row["R2"]

# ===== 绘制热力图 =====
plt.figure(figsize=(10, 8))
sns.heatmap(matrix_r2, annot=False, cmap="coolwarm", vmin=0, vmax=1,
            xticklabels=True, yticklabels=True, cbar_kws={'label': 'R²'})

plt.title("R² Heatmap of Edges", fontsize=14)
plt.xlabel("Target")
plt.ylabel("Source")
plt.tight_layout()
plt.show()