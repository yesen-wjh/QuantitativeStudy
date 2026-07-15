import pandas as pd
import pytest

from quant_learning.strategy import generate_crossover_signals


def test_signal_is_emitted_only_when_crossing() -> None:
    index = pd.date_range("2024-01-01", periods=11, freq="B")
    data = pd.DataFrame(
        {"close": [10, 10, 10, 9, 8, 9, 11, 12, 11, 9, 7]},
        index=index,
    )

    signals = generate_crossover_signals(data, short_window=2, long_window=3)

    assert signals[signals == 1].index.tolist() == [index[6]]
    assert signals[signals == -1].index.tolist() == [index[9]]


def test_signal_rejects_equal_windows() -> None:
    with pytest.raises(ValueError, match="短期窗口必须小于长期窗口"):
        generate_crossover_signals(pd.DataFrame({"close": [10, 11, 12]}), 3, 3)


def test_signal_ignores_first_day_with_valid_long_average() -> None:
    data = pd.DataFrame({"close": [10, 11, 12, 13]})

    signals = generate_crossover_signals(data, short_window=2, long_window=3)

    assert signals.tolist() == [0, 0, 0, 0]
