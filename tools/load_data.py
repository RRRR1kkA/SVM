import torch
import pandas as pd
from torch_geometric.data import Data

def load_dataset(path="DATAset/data.xlsx"):
    df = pd.read_excel("path", sheet_name="Sheet1", skiprows=2, index_col=0)
    # 这里示例性生成特征和边
    x = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    edge_index = generate_edges(x)  # 自定义生成边的方法
    return Data(x=torch.tensor(x, dtype=torch.float),
                edge_index=torch.tensor(edge_index, dtype=torch.long),
                y=torch.tensor(y, dtype=torch.float))

def generate_edges(x):
    # 需要自定义邻接结构，这里假设全连接
    import numpy as np
    n = x.shape[0]
    row = []
    col = []
    for i in range(n):
        for j in range(n):
            if i != j:
                row.append(i)
                col.append(j)
    return [row, col]
