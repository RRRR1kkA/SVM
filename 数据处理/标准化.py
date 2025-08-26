import pandas as pd
from sklearn.preprocessing import MinMaxScaler

input_path ="D:/SVM/DATAset/features.xlsx"
output_path ="D:/SVM/DATAset/features fianl.xlsx"

import pandas as pd
from sklearn.preprocessing import StandardScaler

def standardize_excel(input_path, output_path):
    """
    对 Excel 中的特征进行标准化（除 'years' 列外）

    参数:
        input_path: str, 输入 Excel 文件路径
        output_path: str, 输出 Excel 文件路径
    """
    # 读取 Excel
    df = pd.read_excel(input_path)

    # 确认 'years' 列存在
    if "years" not in df.columns:
        raise ValueError("Excel 中必须包含 'years' 列！")

    # 提取特征列（除 years）
    years = df["years"]
    features = df.drop(columns=["years"])

    # 标准化
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # 转回 DataFrame
    features_scaled_df = pd.DataFrame(features_scaled, columns=features.columns)

    # 合并 years 列
    final_df = pd.concat([years, features_scaled_df], axis=1)

    # 保存到 Excel
    final_df.to_excel(output_path, index=False)
    print(f"标准化完成，结果已保存到: {output_path}")


def normalize_features(input_path, output_path, method="minmax"):
    """
    对 Excel 中的特征进行归一化（除 years 标签外）
    
    参数:
        input_path: str, 输入 Excel 文件路径
        output_path: str, 输出 Excel 文件路径
        method: str, 归一化方法:
                - "minmax": Min-Max 归一化到 [0,1]
                - "zscore": 标准化 (均值0, 方差1)
    """
    # 读取数据
    df = pd.read_excel(input_path)

    # 确认 years 列存在
    if "years" not in df.columns:
        raise ValueError("Excel 中必须包含 'years' 列")

    # 提取特征列（除 years）
    features = df.drop(columns=["years"])

    # 选择归一化方法
    if method == "minmax":
        scaler = MinMaxScaler()
    elif method == "zscore":
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
    else:
        raise ValueError("method 必须是 'minmax' 或 'zscore'")

    # 归一化
    features_scaled = scaler.fit_transform(features)

    # 转回 DataFrame
    features_scaled_df = pd.DataFrame(features_scaled, columns=features.columns)

    # 保留 years 列并合并
    result = pd.concat([df[["years"]], features_scaled_df], axis=1)

    # 保存到 Excel
    result.to_excel(output_path, index=False)

    print(f"归一化完成，结果已保存到 {output_path}")
    
standardize_excel(input_path, output_path)
