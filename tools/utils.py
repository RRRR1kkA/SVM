def mse(pred, true):
    return ((pred - true) ** 2).mean().item()

def r2_score(pred, true):
    true_mean = true.mean()
    ss_tot = ((true - true_mean) ** 2).sum()
    ss_res = ((true - pred) ** 2).sum()
    return 1 - ss_res / ss_tot
