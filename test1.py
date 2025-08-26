import pandas as pd
import networkx as nx

def is_strongly_connected(df):
    """
    检查从 df 构造的有向图是否为强连通图
    """
    G = nx.from_pandas_adjacency(df, create_using=nx.DiGraph)
    return nx.is_strongly_connected(G)

df = pd.read_excel("C:/Users/35329/OneDrive/Desktop/SVRtest.xlsx", sheet_name="Sheet1", skiprows=2, index_col=0)

G = nx.from_pandas_adjacency(df, create_using=nx.DiGraph)

print(G)