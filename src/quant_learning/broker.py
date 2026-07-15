from dataclasses import dataclass
from datetime import date

from quant_learning.models import TradeRecord


@dataclass(frozen=True)
class BrokerConfig:
    initial_cash: float = 100_000.0
    max_position_fraction: float = 0.95
    slippage_rate: float = 0.001
    commission_rate: float = 0.0003
    minimum_commission: float = 5.0
    sell_stamp_duty_rate: float = 0.0005
    lot_size: int = 100


class SimulatedBroker:
    def __init__(self, config: BrokerConfig) -> None:
        self.config = config
        self.cash = config.initial_cash
        self.shares = 0
        self.sellable_shares = 0
        self.position_cost = 0.0
        self.trades: list[TradeRecord] = []

    def start_trading_day(self) -> None:
        self.sellable_shares = self.shares

    def equity(self, price: float) -> float:
        return self.cash + self.shares * price

    def buy(self, trade_date: date, open_price: float) -> TradeRecord:
        fill_price = open_price * (1 + self.config.slippage_rate)
        budget = min(
            self.cash,
            self.equity(open_price) * self.config.max_position_fraction,
        )
        quantity = int(budget // (fill_price * self.config.lot_size))
        quantity *= self.config.lot_size

        while quantity > 0:
            gross = quantity * fill_price
            commission = self._commission(gross)
            if gross + commission <= self.cash:
                break
            quantity -= self.config.lot_size

        if quantity == 0:
            return self._record(
                trade_date,
                "buy",
                0,
                fill_price,
                0.0,
                0.0,
                "rejected_insufficient_cash",
                None,
            )

        gross = quantity * fill_price
        commission = self._commission(gross)
        self.cash -= gross + commission
        self.shares += quantity
        self.position_cost += gross + commission
        return self._record(
            trade_date,
            "buy",
            quantity,
            fill_price,
            commission,
            0.0,
            "filled",
            None,
        )

    def sell(self, trade_date: date, open_price: float) -> TradeRecord:
        fill_price = open_price * (1 - self.config.slippage_rate)
        if self.sellable_shares == 0:
            return self._record(
                trade_date,
                "sell",
                0,
                fill_price,
                0.0,
                0.0,
                "rejected_t_plus_one",
                None,
            )

        quantity = self.sellable_shares
        gross = quantity * fill_price
        commission = self._commission(gross)
        stamp_duty = gross * self.config.sell_stamp_duty_rate
        realized_pnl = gross - commission - stamp_duty - self.position_cost
        self.cash += gross - commission - stamp_duty
        self.shares = 0
        self.sellable_shares = 0
        self.position_cost = 0.0
        return self._record(
            trade_date,
            "sell",
            quantity,
            fill_price,
            commission,
            stamp_duty,
            "filled",
            realized_pnl,
        )

    def _commission(self, gross: float) -> float:
        return max(gross * self.config.commission_rate, self.config.minimum_commission)

    def _record(
        self,
        trade_date: date,
        side: str,
        quantity: int,
        fill_price: float,
        commission: float,
        stamp_duty: float,
        status: str,
        realized_pnl: float | None,
    ) -> TradeRecord:
        trade = TradeRecord(
            date=trade_date,
            side=side,
            quantity=quantity,
            fill_price=fill_price,
            commission=commission,
            stamp_duty=stamp_duty,
            cash_after=self.cash,
            shares_after=self.shares,
            status=status,
            realized_pnl=realized_pnl,
        )
        self.trades.append(trade)
        return trade
