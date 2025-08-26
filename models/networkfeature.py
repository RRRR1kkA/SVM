import numpy as np
import pandas as pd
import math
import networkx as nx

def SmallWorldfeature(df):

    # 转换为运积矩阵
    matrix = df.values
    G = nx.from_numpy_array(matrix, create_using=nx.DiGraph)

    # 移除权重为0的边
    G.remove_edges_from([(u, v) for u, v, d in G.edges(data=True) if d['weight'] == 0])

    # 得到最大强连通子图
    if nx.is_strongly_connected(G):
        subgraph = G.copy()
    else:
        largest_scc = max(nx.strongly_connected_components(G), key=len)
        subgraph = G.subgraph(largest_scc).copy()

    # 计算平均路径长度（在最大强连通子图上）
    avg_path_length = nx.average_shortest_path_length(subgraph)

    # 计算平均聚合系数（对整个图，需转为无向图）
    avg_clustering = nx.average_clustering(G.to_undirected())

    print(f"Average Path Length (on largest strongly connected component): {avg_path_length:.4f}")
    print(f"Average Clustering Coefficient (whole graph): {avg_clustering:.4f}")

    return avg_path_length, avg_clustering

    
def NodeFeatures(df):
    """
    分析网络节点特征：
    - 出度 / 入度（加权）
    - Pagerank
    - 介数中心性 / 接近中心性
    """
    G = nx.from_pandas_adjacency(df, create_using=nx.DiGraph)

    features = pd.DataFrame(index=df.index)
    features['out_degree'] = dict(G.out_degree(weight='weight')).values()
    features['in_degree'] = dict(G.in_degree(weight='weight')).values()
    features['pagerank'] = nx.pagerank(G, weight='weight').values()
    features['betweenness'] = nx.betweenness_centrality(G, weight='weight').values()
    features['closeness'] = nx.closeness_centrality(G, distance='weight').values()

    return features

def CommunityStructure(df):
    """
    提取网络社群结构（使用 Louvain 方法）
    输出：每个节点对应的社群编号
    """
    import community as community_louvain  # pip install python-louvain

    G = nx.from_pandas_adjacency(df, create_using=nx.Graph)
    partition = community_louvain.best_partition(G, weight='weight')

    community_df = pd.DataFrame.from_dict(partition, orient='index', columns=['community'])
    community_df.index.name = 'node'

    return community_df.sort_index()