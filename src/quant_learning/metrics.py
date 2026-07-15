from quant_learning.models import BacktestResult


def calculate_metrics(
    result: BacktestResult,
    initial_cash: float,
) -> dict[str, float | int]:
    curve = result.equity_curve
    final_equity = float(curve["total_equity"].iloc[-1])
    total_return = final_equity / initial_cash - 1
    completed_sells = [
        trade
        for trade in result.trades
        if trade.side == "sell" and trade.status == "filled"
    ]
    winning_sells = sum(trade.realized_pnl > 0 for trade in completed_sells)

    return {
        "final_equity": final_equity,
        "total_return": total_return,
        "annualized_return": (1 + total_return) ** (252 / len(curve)) - 1,
        "max_drawdown": float(curve["drawdown"].min()),
        "trade_count": len(
            [trade for trade in result.trades if trade.status == "filled"]
        ),
        "win_rate": (
            winning_sells / len(completed_sells) if completed_sells else 0.0
        ),
    }
