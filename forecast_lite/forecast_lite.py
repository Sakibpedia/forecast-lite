import numpy as np


def moving_average(series, window=3):
    values = np.asarray(series, float)
    return np.convolve(values, np.ones(window) / window, mode="valid")


def exponential_smoothing(series, alpha=0.3):
    values = np.asarray(series, float)
    out = [values[0]]
    for value in values[1:]:
        out.append(alpha * value + (1 - alpha) * out[-1])
    return np.array(out)


def backtest(series, method, horizon=1):
    values = np.asarray(series, float)
    errors = []
    for i in range(len(values) - horizon):
        pred = method(values[: i + 1])[-1]
        errors.append(abs(pred - values[i + horizon]))
    return float(np.mean(errors)) if errors else 0.0
