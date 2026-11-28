import numpy as np
from forecast_lite.forecast_lite import backtest, exponential_smoothing, moving_average


def test_forecast_baselines():
    series = np.arange(10, dtype=float)
    assert len(moving_average(series, 3)) == 8
    smoothed = exponential_smoothing(series, 0.5)
    assert smoothed[0] == 0 and len(smoothed) == 10
    assert backtest(series, lambda s: exponential_smoothing(s, 0.5)) >= 0
