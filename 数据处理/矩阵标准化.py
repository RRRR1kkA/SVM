import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# 输入输出路径
input_path ="D:/SVM/DATAset/Netwowrks data.xlsx"
output_path ="D:/SVM/DATAset/Netwowrks data final.xlsx"


# 需要处理的年份范围
years = list(range(2010, 2021))

# 存储标准化后的结果
normalized_data = {}

scaler = MinMaxScaler()

# 遍历所有年份对应的 sheet
for year in years:
    df = pd.read_excel(input_path, sheet_name=str(year), index_col=0)

    # 转为 numpy 数组
    matrix = df.values.astype(float)

    # 找到非零元素的位置
    mask = matrix != 0

    # 提取非零元素
    non_zero_values = matrix[mask].reshape(-1, 1)

    # 对非零元素进行标准化
    scaled_values = scaler.fit_transform(non_zero_values).flatten()

    # 将标准化后的值填回原矩阵
    matrix_scaled = matrix.copy()
    matrix_scaled[mask] = scaled_values

    # 保存结果
    normalized_data[year] = pd.DataFrame(matrix_scaled, index=df.index, columns=df.columns)

# 导出到新的 Excel 文件
with pd.ExcelWriter(output_path) as writer:
    for year, data in normalized_data.items():
        data.to_excel(writer, sheet_name=str(year))
