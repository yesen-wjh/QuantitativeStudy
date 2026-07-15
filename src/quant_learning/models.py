from dataclasses import dataclass
from datetime import date

import pandas as pd


@dataclass(frozen=True)
class TradeRecord:
    date: date
    side: str
    quantity: int
    fill_price: float
    commission: float
    stamp_duty: float
    cash_after: float
    shares_after: int
    status: str
    realized_pnl: float | None


@dataclass(frozen=True)
class EquityPoint:
    date: date
    cash: float
    market_value: float
    total_equity: float
    drawdown: float


@dataclass(frozen=True)
class BacktestResult:
    trades: list[TradeRecord]
    equity_curve: pd.DataFrame
