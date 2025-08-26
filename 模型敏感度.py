import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from pyswarm import pso  # 粒子群优化

# ---------------------
# 1. 读取数据
# ---------------------
input_path = "C:/Users/35329/OneDrive/Desktop/模型敏感度试验/特征变量+预测.xlsx"
input2_path = "C:/Users/35329/OneDrive/Desktop/模型敏感度试验/data.xlsx"

# 读取
df_features = pd.read_excel(input_path)
df_target = pd.read_excel(input2_path)

# 合并
df = pd.merge(df_features, df_target, on="years")

# years 列转字符串
df['years'] = df['years'].astype(str).str.strip()

# 训练数据 (2010-2020)
train_data = df[df['years'].str.fullmatch(r"\d+")]

X_train = train_data.iloc[:, 1:-1].values   # 特征
y_train = train_data.iloc[:, -1].values     # 目标

# ---------------------
# 2. 加入 2035 三个情景
# ---------------------
low = np.array([[87,337392358.8,11436870.04,0.230417949,13444136.6]])
medium = np.array([[91,521161292.1,12316213.62,0.169654117,20855105.89]])
high = np.array([[95,913124793.8,13258340.11,0.1241202,1949861.14]])

X_pred = np.vstack([low, medium, high])

# ---------------------
# 3. 标准化（训练集 + 预测集一起 fit）
# ---------------------
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_all = np.vstack([X_train, X_pred])   # 合并
X_all_scaled = scaler_X.fit_transform(X_all)

# 切分回来
X_train_scaled = X_all_scaled[:len(X_train)]
X_pred_scaled = X_all_scaled[len(X_train):]

y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()

# ---------------------
# 4. 训练SVR并预测
# ---------------------
# 固定参数 (你可以修改 C, gamma, epsilon)
final_model = SVR(C=100, gamma=0.1, epsilon=0.01)
final_model.fit(X_train_scaled, y_train_scaled)

y_pred_scaled = final_model.predict(X_pred_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

# ---------------------
# 5. 输出结果
# ---------------------
scenarios = ["2035low", "2035medium", "2035high"]
for s, v in zip(scenarios, y_pred):
    print(f"{s}: {v:.4f}")



