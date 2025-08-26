import pandas as pd
import networkx as nx
import numpy as np
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler

'''# 原特征提取函数（略）...

# 滑动窗口构建训练集
# feature_dict: {year: edge_feature_df}，每行为(from,to)边，列为特征 + 'weight'（真实边值）
def build_svr_training_data(feature_dict, window_size=3):
    years = sorted(feature_dict.keys())
    X, y = [], []
    edge_keys = None

    for i in range(len(years) - window_size):
        X_window = []
        valid = True
        for j in range(window_size):
            df = feature_dict[years[i + j]]
            if edge_keys is None:
                edge_keys = df.index
            elif not all(df.index == edge_keys):
                valid = False
                break
            X_window.append(df.drop(columns='weight').values)
        if not valid:
            continue
        X.append(np.concatenate(X_window, axis=1))
        y.append(feature_dict[years[i + window_size]].loc[edge_keys, 'weight'].values)

    return np.vstack(X), np.vstack(y), edge_keys

# 训练 + 未来预测（自动递推预测未来 N 年）
def predict_future_edges_svr(feature_dict, predict_years, window_size=3):
    X_train, y_train, edge_index = build_svr_training_data(feature_dict, window_size)
    scaler_x = StandardScaler().fit(X_train)
    scaler_y = StandardScaler().fit(y_train)
    X_scaled = scaler_x.transform(X_train)
    y_scaled = scaler_y.transform(y_train)

    models = [SVR(kernel='rbf') for _ in range(y_train.shape[1])]
    for i, model in enumerate(models):
        model.fit(X_scaled, y_scaled[:, i])

    last_years = sorted(feature_dict.keys())[-window_size:]
    future_predictions = {}

    for year in predict_years:
        X_future = np.concatenate([feature_dict[y].drop(columns='weight').values for y in last_years], axis=1)
        X_future_scaled = scaler_x.transform([X_future.flatten()])
        y_pred_scaled = [model.predict(X_future_scaled)[0] for model in models]
        y_pred = scaler_y.inverse_transform([y_pred_scaled])[0]

        edge_df = pd.DataFrame({'weight': y_pred}, index=edge_index)
        feature_dict[year] = edge_df.copy()  # 可补充新的特征
        last_years = last_years[1:] + [year]
        future_predictions[year] = edge_df

    return future_predictions


import pandas as pd
import networkx as nx
import numpy as np
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler'''
import pandas as pd
import networkx as nx
import numpy as np
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler

# 原特征提取函数（略）...

# 滑动窗口构建训练集
# feature_dict: {year: edge_feature_df}，每行为(from,to)边，列为特征 + 'weight'（真实边值）
# node_feature_dict: {year: node_feature_df}，index 为节点编号，列为外部节点特征
def build_svr_training_data(feature_dict, node_feature_dict=None, window_size=3):
    years = sorted(feature_dict.keys())  # 获取所有年份，按时间排序
    X, y = [], []  # 初始化输入特征和目标列表
    edge_keys = None  # 用于记录边索引一致性

    for i in range(len(years) - window_size):
        X_window = []
        valid = True
        for j in range(window_size):
            df = feature_dict[years[i + j]]
            if edge_keys is None:
                edge_keys = df.index  # 设置第一个窗口的边索引为基准
            elif not all(df.index == edge_keys):
                valid = False  # 边不一致则跳过
                break

            X_part = df.drop(columns='weight').values  # 提取边的特征

            # 如果有节点特征，则加入源/目标节点的外部特征
            if node_feature_dict:
                nf = node_feature_dict[years[i + j]]
                source_features = []
                target_features = []
                for u, v in df.index:
                    source_features.append(nf.loc[u].values)
                    target_features.append(nf.loc[v].values)
                X_part = np.hstack([X_part, source_features, target_features])

            X_window.append(X_part)

        if not valid:
            continue

        # 将时间窗口内的特征合并，并对应标签y
        X.append(np.concatenate(X_window, axis=1))
        y.append(feature_dict[years[i + window_size]].loc[edge_keys, 'weight'].values)

    return np.vstack(X), np.vstack(y), edge_keys

# 训练 + 未来预测（自动递推预测未来 N 年）
# node_feature_dict: {year: node_feature_df} 与上面一致
def predict_future_edges_svr(feature_dict, predict_years, window_size=3, node_feature_dict=None):
    # 构建训练数据和标准化器
    X_train, y_train, edge_index = build_svr_training_data(feature_dict, node_feature_dict, window_size)
    scaler_x = StandardScaler().fit(X_train)
    scaler_y = StandardScaler().fit(y_train)
    X_scaled = scaler_x.transform(X_train)
    y_scaled = scaler_y.transform(y_train)

    # 针对每一条边训练一个SVR模型
    models = [SVR(kernel='rbf') for _ in range(y_train.shape[1])]
    for i, model in enumerate(models):
        model.fit(X_scaled, y_scaled[:, i])

    last_years = sorted(feature_dict.keys())[-window_size:]  # 最近窗口年
    future_predictions = {}  # 存储预测结果

    for year in predict_years:
        X_future_parts = []
        for y in last_years:
            df = feature_dict[y].drop(columns='weight')
            X_part = df.values

            # 添加节点特征
            if node_feature_dict:
                nf = node_feature_dict[y]
                source_features = []
                target_features = []
                for u, v in df.index:
                    source_features.append(nf.loc[u].values)
                    target_features.append(nf.loc[v].values)
                X_part = np.hstack([X_part, source_features, target_features])

            X_future_parts.append(X_part)

        # 滑动窗口拼接
        X_future = np.concatenate(X_future_parts, axis=1)
        X_future_scaled = scaler_x.transform(X_future)

        # 每条边单独预测
        y_pred_scaled = np.array([model.predict(X_future_scaled[:, i:i+1]).ravel() for i, model in enumerate(models)]).T[0]
        y_pred = scaler_y.inverse_transform([y_pred_scaled])[0]

        # 存储预测结果
        edge_df = pd.DataFrame({'weight': y_pred}, index=edge_index)
        feature_dict[year] = edge_df.copy()
        last_years = last_years[1:] + [year]  # 向前滑动窗口
        future_predictions[year] = edge_df

    return future_predictions
