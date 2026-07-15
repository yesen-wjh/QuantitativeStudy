import pandas as pd


def generate_crossover_signals(
    data: pd.DataFrame,
    short_window: int = 5,
    long_window: int = 20,
) -> pd.Series:
    if short_window <= 0 or long_window <= 0:
        raise ValueError("均线窗口必须为正整数")
    if short_window >= long_window:
        raise ValueError("短期窗口必须小于长期窗口")
    if len(data) < long_window:
        raise ValueError("数据不足以计算长期均线")

    short_average = data["close"].rolling(
        short_window,
        min_periods=short_window,
    ).mean()
    long_average = data["close"].rolling(
        long_window,
        min_periods=long_window,
    ).mean()
    is_above = short_average > long_average
    valid_average = short_average.notna() & long_average.notna()
    previous_valid_average = valid_average.shift(1, fill_value=False)
    crossed_up = (
        valid_average
        & previous_valid_average
        & is_above
        & ~is_above.shift(1, fill_value=False)
    )
    crossed_down = (
        valid_average
        & previous_valid_average
        & ~is_above
        & is_above.shift(1, fill_value=False)
    )

    signals = pd.Series(0, index=data.index, dtype="int64")
    signals = signals.mask(crossed_up, 1)
    return signals.mask(crossed_down, -1)
