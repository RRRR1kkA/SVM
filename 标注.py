import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import PatternFill

# ===== 输入输出路径 =====
network_path = "D:/SVM/DATAset/Netwowrks data.xlsx"
result_path = "D:/SVM/testresult.xlsx"
output_path = "D:/SVM/Netwowrks data_marked.xlsx"

years = list(range(2010, 2021))  # 11年

# ===== 1. 读取R2结果 =====
r2_df = pd.read_excel(result_path)

# 过滤R2 > 0.8的边
high_r2_edges = r2_df[r2_df["R2"] > 0.8]

# 转换为集合方便查找
high_r2_set = set(zip(high_r2_edges["source"], high_r2_edges["target"]))

# ===== 2. 打开原始网络Excel并标注 =====
wb = load_workbook(network_path)
red_fill = PatternFill(start_color="FFFF0000", end_color="FFFF0000", fill_type="solid")

for year in years:
    ws = wb[str(year)]

    # 找到行列标签
    rows = [cell.value for cell in ws[3] if cell.value is not None]  # 第3行是列标签
    cols = []
    for row in ws.iter_rows(min_row=4, max_row=ws.max_row, min_col=1, max_col=1):
        if row[0].value is not None:
            cols.append(row[0].value)

    # 遍历单元格，找到对应的边
    for i, source in enumerate(cols, start=4):
        for j, target in enumerate(rows, start=2):
            if (source, target) in high_r2_set:
                ws.cell(row=i, column=j).fill = red_fill

# ===== 3. 保存新文件 =====
wb.save(output_path)
print("标注完成，保存到:", output_path)