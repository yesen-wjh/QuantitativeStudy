import pandas as pd
import pytest

from quant_learning.metrics import calculate_metrics
from quant_learning.models import BacktestResult, TradeRecord


def test_metrics_calculates_return_and_drawdown() -> None:
    curve = pd.DataFrame(
        {
            "total_equity": [100.0, 120.0, 90.0, 110.0],
            "drawdown": [0.0, 0.0, -0.25, -1 / 12],
        }
    )

    metrics = calculate_metrics(BacktestResult([], curve), 100.0)

    assert metrics["total_return"] == pytest.approx(0.1)
    assert metrics["max_drawdown"] == pytest.approx(-0.25)
    assert metrics["trade_count"] == 0
    assert metrics["win_rate"] == 0.0


def test_metrics_calculates_win_rate_from_realized_pnl() -> None:
    curve = pd.DataFrame({"total_equity": [100.0], "drawdown": [0.0]})
    trades = [
        TradeRecord(pd.Timestamp("2024-01-02").date(), "sell", 100, 10, 5, 0, 100, 0, "filled", 10),
        TradeRecord(pd.Timestamp("2024-01-03").date(), "sell", 100, 10, 5, 0, 100, 0, "filled", -5),
    ]

    metrics = calculate_metrics(BacktestResult(trades, curve), 100.0)

    assert metrics["win_rate"] == 0.5
