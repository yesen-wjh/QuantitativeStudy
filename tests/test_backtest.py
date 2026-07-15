import pandas as pd

from quant_learning.backtest import run_backtest
from quant_learning.broker import BrokerConfig


def test_backtest_executes_prior_signal_at_next_open() -> None:
    index = pd.date_range("2024-01-02", periods=3, freq="B")
    data = pd.DataFrame(
        {"open": [10.0, 20.0, 21.0], "close": [10.0, 20.0, 21.0]},
        index=index,
    )
    signals = pd.Series([1, 0, 0], index=index)

    result = run_backtest(
        data,
        signals,
        BrokerConfig(initial_cash=10_000, max_position_fraction=1.0),
    )

    assert result.trades[0].date == index[1].date()
    assert result.trades[0].fill_price == 20.0 * 1.001
    assert len(result.equity_curve) == 3
    assert result.equity_curve.iloc[1]["cash"] < 10_000
