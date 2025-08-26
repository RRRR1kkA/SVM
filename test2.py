import numpy as np
from pyswarm import pso
from sklearn.svm import SVR
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

def svr_cv_rmse(params, X, y, cv=3, random_state=None):
    """
    交叉验证评估函数（目标函数）
    params: [C, gamma, epsilon]
    X, y: 数据
    返回：CV 平均 RMSE
    """
    C, gamma, epsilon = params
    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    rmses = []
    for train_idx, val_idx in kf.split(X):
        model = SVR(kernel='rbf', C=C, gamma=gamma, epsilon=epsilon)
        model.fit(X[train_idx], y[train_idx])
        y_pred = model.predict(X[val_idx])
        rmses.append(np.sqrt(mean_squared_error(y[val_idx], y_pred)))
    return np.mean(rmses)

def pso_optimize_svr_pyswarm(X, y,
                             bounds_C=(1e-2, 1e3),
                             bounds_gamma=(1e-4, 10),
                             bounds_epsilon=(1e-4, 1.0),
                             swarmsize=20, maxiter=30, cv=3, random_state=None):
    """
    用 pyswarm.pso 优化 SVR 参数
    返回: (best_C, best_gamma, best_epsilon)
    """
    lb = [bounds_C[0], bounds_gamma[0], bounds_epsilon[0]]
    ub = [bounds_C[1], bounds_gamma[1], bounds_epsilon[1]]

    def objective(params):
        return svr_cv_rmse(params, X, y, cv=cv, random_state=random_state)

    best_params, best_score = pso(objective, lb, ub,
                                  swarmsize=swarmsize,
                                  maxiter=maxiter,
                                  debug=True)
    return best_params[0], best_params[1], best_params[2], best_score
