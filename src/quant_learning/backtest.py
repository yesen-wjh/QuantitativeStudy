import pandas as pd

from quant_learning.broker import BrokerConfig, SimulatedBroker
from quant_learning.models import BacktestResult


def run_backtest(
    data: pd.DataFrame,
    signals: pd.Series,
    config: BrokerConfig,
) -> BacktestResult:
    if not data.index.equals(signals.index):
        raise ValueError("行情数据和信号索引必须一致")

    broker = SimulatedBroker(config)
    records: list[dict[str, float | pd.Timestamp]] = []
    high_water_mark = config.initial_cash

    for position, (timestamp, bar) in enumerate(data.iterrows()):
        broker.start_trading_day()
        if position > 0:
            previous_signal = int(signals.iloc[position - 1])
            if previous_signal == 1 and broker.shares == 0:
                broker.buy(timestamp.date(), float(bar["open"]))
            elif previous_signal == -1 and broker.shares > 0:
                broker.sell(timestamp.date(), float(bar["open"]))

        close_price = float(bar["close"])
        total_equity = broker.equity(close_price)
        high_water_mark = max(high_water_mark, total_equity)
        records.append(
            {
                "date": timestamp,
                "cash": broker.cash,
                "market_value": broker.shares * close_price,
                "total_equity": total_equity,
                "drawdown": total_equity / high_water_mark - 1,
            }
        )

    equity_curve = pd.DataFrame(records).set_index("date")
    return BacktestResult(broker.trades, equity_curve)
