from datetime import date

import pytest

from quant_learning.broker import BrokerConfig, SimulatedBroker


def test_buy_uses_whole_lot_and_minimum_commission() -> None:
    broker = SimulatedBroker(
        BrokerConfig(initial_cash=10_000, max_position_fraction=0.95)
    )
    broker.start_trading_day()

    trade = broker.buy(date(2024, 1, 2), 10.0)

    assert (trade.status, trade.quantity, trade.commission) == ("filled", 900, 5.0)
    assert (broker.shares, broker.sellable_shares) == (900, 0)


def test_buy_rejects_when_cash_cannot_buy_one_lot() -> None:
    broker = SimulatedBroker(BrokerConfig(initial_cash=1_000))
    broker.start_trading_day()

    trade = broker.buy(date(2024, 1, 2), 20.0)

    assert trade.status == "rejected_insufficient_cash"
    assert broker.shares == 0


def test_t_plus_one_rejects_same_day_sale_then_allows_next_day() -> None:
    broker = SimulatedBroker(BrokerConfig(initial_cash=10_000))
    broker.start_trading_day()
    broker.buy(date(2024, 1, 2), 10.0)

    assert broker.sell(date(2024, 1, 2), 11.0).status == "rejected_t_plus_one"

    broker.start_trading_day()
    trade = broker.sell(date(2024, 1, 3), 11.0)

    assert trade.status == "filled"
    assert trade.stamp_duty == pytest.approx(900 * 11.0 * 0.999 * 0.0005)
    assert trade.realized_pnl is not None
    assert broker.shares == 0
