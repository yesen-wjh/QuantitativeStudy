# A 股量化学习项目实施计划

> **供自动化开发者使用：** 必须使用 `superpowers:subagent-driven-development`（推荐）或 `superpowers:executing-plans` 逐项执行本计划。步骤使用复选框语法跟踪。

**目标：** 建立可本地运行的 A 股均线回测与模拟交易项目，输出交易明细、账户权益曲线和绩效指标。

**架构：** 数据层读取并校验 CSV；策略层只在收盘后生成信号；回测器在下一交易日开盘调用模拟券商；券商独立维护现金、持仓、费用、整手和 T+1；指标与命令入口只消费回测结果。

**技术栈：** Python 3.11+、pandas、matplotlib、pytest、标准库 `dataclasses`、`pathlib`、`csv`。

## 全局约束

- 仅本地回测和模拟交易，禁止网络请求、券商连接和真实下单。
- 只支持单股票、现金账户、只做多、无杠杆。
- CSV 列固定为 `date,open,high,low,close,volume`；日期升序，价格为正。
- 默认均线为 5 日和 20 日；信号只能在次日开盘成交。
- 初始资金 100,000 元，最大仓位 95%，单边滑点 0.1%，佣金万分之三且最低 5 元，卖出印花税万分之五。
- 买入数量为 100 股整数倍；当日买入不得当日卖出。
- 输出为 `outputs/trades.csv`、`outputs/equity_curve.csv`、`outputs/equity_curve.png`。
- 年化收益按 252 个交易日计算；最大回撤基于每日总权益的历史高点。

## 文件结构

| 路径 | 责任 |
| --- | --- |
| `pyproject.toml` | 包配置、依赖和 pytest 的 `src` 路径。 |
| `data/sample_a_share.csv` | 至少 60 个交易日的合成日线示例。 |
| `src/quant_learning/models.py` | 订单、每日权益、回测结果数据结构。 |
| `src/quant_learning/data.py` | CSV 读取和校验。 |
| `src/quant_learning/strategy.py` | 均线交叉信号。 |
| `src/quant_learning/broker.py` | 成交、成本、现金、持仓、T+1。 |
| `src/quant_learning/backtest.py` | 次日开盘执行和每日净值记录。 |
| `src/quant_learning/metrics.py` | 收益、年化、回撤、胜率。 |
| `src/quant_learning/main.py` | 命令入口、CSV 和图表输出。 |
| `tests/` | 各边界的确定性测试。 |

### 任务 1：建立骨架、领域模型和行情校验

**文件：** 创建 `pyproject.toml`、`src/quant_learning/__init__.py`、`src/quant_learning/models.py`、`src/quant_learning/data.py`、`data/sample_a_share.csv`、`tests/test_data.py`。

**接口：** `load_market_data(path: Path) -> pd.DataFrame` 返回以升序日期为索引的数据；`TradeRecord`、`EquityPoint`、`BacktestResult` 为后续模块的唯一共享模型。

- [ ] **步骤 1：先写失败测试。** 在 `tests/test_data.py` 写入：

```python
from pathlib import Path
import pytest
from quant_learning.data import load_market_data


def test_load_market_data_sorts_dates(tmp_path: Path) -> None:
    path = tmp_path / "prices.csv"
    path.write_text("date,open,high,low,close,volume\\n2024-01-03,11,12,10,11.5,1000\\n2024-01-02,10,11,9,10.5,900\\n", encoding="utf-8")
    assert list(load_market_data(path).index.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-03"]


def test_load_market_data_rejects_missing_column(tmp_path: Path) -> None:
    path = tmp_path / "prices.csv"
    path.write_text("date,open,high,low,close\\n2024-01-02,10,11,9,10\\n", encoding="utf-8")
    with pytest.raises(ValueError, match="缺少列: volume"):
        load_market_data(path)
```

- [ ] **步骤 2：验证失败。** 运行 `pytest tests/test_data.py -v`，预期因模块不存在而失败。

- [ ] **步骤 3：实现最小数据层。** 在 `pyproject.toml` 添加以下内容：

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "quant-learning"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["pandas>=2.2", "matplotlib>=3.8"]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

在 `src/quant_learning/models.py` 写入：

```python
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
```

在 `src/quant_learning/data.py` 写入：

```python
from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume")
PRICE_COLUMNS = ("open", "high", "low", "close")


def load_market_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"找不到行情文件: {path}")
    data = pd.read_csv(path)
    missing = [name for name in REQUIRED_COLUMNS if name not in data.columns]
    if missing:
        raise ValueError(f"缺少列: {', '.join(missing)}")
    data = data.loc[:, REQUIRED_COLUMNS].copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    if data["date"].duplicated().any():
        raise ValueError("日期不能重复")
    for name in PRICE_COLUMNS:
        data[name] = pd.to_numeric(data[name], errors="raise")
    if (data.loc[:, PRICE_COLUMNS] <= 0).any().any():
        raise ValueError("价格必须为正数")
    data["volume"] = pd.to_numeric(data["volume"], errors="raise")
    if (data["volume"] < 0).any():
        raise ValueError("成交量不能为负数")
    return data.sort_values("date").set_index("date")
```

创建空的 `__init__.py`；用合成的正数价格在 `sample_a_share.csv` 写入至少 60 个交易日，包含一次上涨和一次下跌，以保证默认均线产生完整买卖交易。

- [ ] **步骤 4：验证通过。** 运行 `pytest tests/test_data.py -v`，预期 2 个测试通过。

- [ ] **步骤 5：提交。** 运行 `git add pyproject.toml data/sample_a_share.csv src/quant_learning tests/test_data.py`，再运行 `git commit -m "feat: add market data validation"`。

### 任务 2：实现均线交叉策略

**文件：** 创建 `src/quant_learning/strategy.py` 和 `tests/test_strategy.py`。

**接口：** `generate_crossover_signals(data: pd.DataFrame, short_window: int = 5, long_window: int = 20) -> pd.Series`。返回值只有 `1`、`0`、`-1`，分别代表当天收盘后形成的买入、持有、卖出信号。

- [ ] **步骤 1：先写失败测试。** 在 `tests/test_strategy.py` 写入：

```python
import pandas as pd
import pytest
from quant_learning.strategy import generate_crossover_signals


def test_signal_is_emitted_only_when_crossing() -> None:
    index = pd.date_range("2024-01-01", periods=11, freq="B")
    data = pd.DataFrame({"close": [10, 10, 10, 9, 8, 9, 11, 12, 11, 9, 7]}, index=index)
    signals = generate_crossover_signals(data, short_window=2, long_window=3)
    assert signals[signals == 1].index.tolist() == [index[6]]
    assert signals[signals == -1].index.tolist() == [index[9]]


def test_signal_rejects_equal_windows() -> None:
    with pytest.raises(ValueError, match="短期窗口必须小于长期窗口"):
        generate_crossover_signals(pd.DataFrame({"close": [10, 11, 12]}), 3, 3)
```

- [ ] **步骤 2：验证失败。** 运行 `pytest tests/test_strategy.py -v`，预期因策略模块不存在而失败。

- [ ] **步骤 3：实现策略。** 在 `src/quant_learning/strategy.py` 写入：

```python
import pandas as pd


def generate_crossover_signals(data: pd.DataFrame, short_window: int = 5, long_window: int = 20) -> pd.Series:
    if short_window <= 0 or long_window <= 0:
        raise ValueError("均线窗口必须为正整数")
    if short_window >= long_window:
        raise ValueError("短期窗口必须小于长期窗口")
    if len(data) < long_window:
        raise ValueError("数据不足以计算长期均线")
    short_ma = data["close"].rolling(short_window, min_periods=short_window).mean()
    long_ma = data["close"].rolling(long_window, min_periods=long_window).mean()
    is_above = short_ma > long_ma
    buy = is_above & ~is_above.shift(1, fill_value=False)
    sell = ~is_above & is_above.shift(1, fill_value=False)
    return pd.Series(0, index=data.index, dtype="int64").mask(buy, 1).mask(sell, -1)
```

- [ ] **步骤 4：验证通过。** 运行 `pytest tests/test_strategy.py -v`，预期 2 个测试通过。

- [ ] **步骤 5：提交。** 运行 `git add src/quant_learning/strategy.py tests/test_strategy.py`，再运行 `git commit -m "feat: add moving average signals"`。

### 任务 3：实现 A 股模拟券商

**文件：** 创建 `src/quant_learning/broker.py` 和 `tests/test_broker.py`。

**接口：** `BrokerConfig` 保存默认参数；`SimulatedBroker.start_trading_day()` 释放既有可卖持仓；`buy()` 和 `sell()` 返回 `TradeRecord`；`equity(price)` 返回现金与持仓市值之和。

- [ ] **步骤 1：先写失败测试。** 在 `tests/test_broker.py` 写入：

```python
from datetime import date
import pytest
from quant_learning.broker import BrokerConfig, SimulatedBroker


def test_buy_uses_whole_lot_and_minimum_commission() -> None:
    broker = SimulatedBroker(BrokerConfig(initial_cash=10_000, max_position_fraction=0.95))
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
```

- [ ] **步骤 2：验证失败。** 运行 `pytest tests/test_broker.py -v`，预期因券商模块不存在而失败。

- [ ] **步骤 3：实现券商。** 在 `src/quant_learning/broker.py` 写入：

```python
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
        self.config, self.cash = config, config.initial_cash
        self.shares = self.sellable_shares = 0
        self.position_cost = 0.0
        self.trades: list[TradeRecord] = []

    def start_trading_day(self) -> None:
        self.sellable_shares = self.shares

    def equity(self, price: float) -> float:
        return self.cash + self.shares * price

    def buy(self, trade_date: date, open_price: float) -> TradeRecord:
        fill = open_price * (1 + self.config.slippage_rate)
        budget = min(self.cash, self.equity(open_price) * self.config.max_position_fraction)
        quantity = int(budget // (fill * self.config.lot_size)) * self.config.lot_size
        while quantity and quantity * fill + self._commission(quantity * fill) > self.cash:
            quantity -= self.config.lot_size
        if quantity == 0:
            return self._record(trade_date, "buy", 0, fill, 0.0, 0.0, "rejected_insufficient_cash", None)
        gross, fee = quantity * fill, self._commission(quantity * fill)
        self.cash -= gross + fee
        self.shares += quantity
        self.position_cost += gross + fee
        return self._record(trade_date, "buy", quantity, fill, fee, 0.0, "filled", None)

    def sell(self, trade_date: date, open_price: float) -> TradeRecord:
        fill = open_price * (1 - self.config.slippage_rate)
        if self.sellable_shares == 0:
            return self._record(trade_date, "sell", 0, fill, 0.0, 0.0, "rejected_t_plus_one", None)
        quantity, gross = self.sellable_shares, self.sellable_shares * fill
        fee, tax = self._commission(gross), gross * self.config.sell_stamp_duty_rate
        pnl = gross - fee - tax - self.position_cost
        self.cash += gross - fee - tax
        self.shares = self.sellable_shares = 0
        self.position_cost = 0.0
        return self._record(trade_date, "sell", quantity, fill, fee, tax, "filled", pnl)

    def _commission(self, gross: float) -> float:
        return max(gross * self.config.commission_rate, self.config.minimum_commission)

    def _record(self, day: date, side: str, quantity: int, fill: float, fee: float, tax: float, status: str, pnl: float | None) -> TradeRecord:
        trade = TradeRecord(day, side, quantity, fill, fee, tax, self.cash, self.shares, status, pnl)
        self.trades.append(trade)
        return trade
```

- [ ] **步骤 4：验证通过。** 运行 `pytest tests/test_broker.py -v`，预期 3 个测试通过。

- [ ] **步骤 5：提交。** 运行 `git add src/quant_learning/broker.py tests/test_broker.py`，再运行 `git commit -m "feat: simulate A-share broker rules"`。

### 任务 4：实现回测循环和绩效指标

**文件：** 创建 `src/quant_learning/backtest.py`、`src/quant_learning/metrics.py`、`tests/test_backtest.py` 和 `tests/test_metrics.py`。

**接口：** `run_backtest(data, signals, config) -> BacktestResult` 只执行前一交易日的信号；`calculate_metrics(result, initial_cash) -> dict[str, float | int]` 返回最终权益、总收益、年化、最大回撤、成交次数和胜率。

- [ ] **步骤 1：先写失败测试。** 在 `tests/test_backtest.py` 写入：

```python
import pandas as pd
from quant_learning.backtest import run_backtest
from quant_learning.broker import BrokerConfig


def test_backtest_executes_prior_signal_at_next_open() -> None:
    index = pd.date_range("2024-01-02", periods=3, freq="B")
    data = pd.DataFrame({"open": [10.0, 20.0, 21.0], "close": [10.0, 20.0, 21.0]}, index=index)
    signals = pd.Series([1, 0, 0], index=index)
    result = run_backtest(data, signals, BrokerConfig(initial_cash=10_000, max_position_fraction=1.0))
    assert result.trades[0].date == index[1].date()
    assert result.trades[0].fill_price == 20.0 * 1.001
    assert len(result.equity_curve) == 3
```

在 `tests/test_metrics.py` 写入：

```python
import pandas as pd
from quant_learning.metrics import calculate_metrics
from quant_learning.models import BacktestResult


def test_metrics_calculates_return_and_drawdown() -> None:
    curve = pd.DataFrame({"total_equity": [100.0, 120.0, 90.0, 110.0], "drawdown": [0.0, 0.0, -0.25, -1 / 12]})
    metrics = calculate_metrics(BacktestResult([], curve), 100.0)
    assert metrics["total_return"] == 0.1
    assert metrics["max_drawdown"] == -0.25
    assert metrics["trade_count"] == 0
```

- [ ] **步骤 2：验证失败。** 运行 `pytest tests/test_backtest.py tests/test_metrics.py -v`，预期因模块不存在而失败。

- [ ] **步骤 3：实现回测器。** 在 `src/quant_learning/backtest.py` 写入：

```python
import pandas as pd
from quant_learning.broker import BrokerConfig, SimulatedBroker
from quant_learning.models import BacktestResult


def run_backtest(data: pd.DataFrame, signals: pd.Series, config: BrokerConfig) -> BacktestResult:
    if not data.index.equals(signals.index):
        raise ValueError("行情数据和信号索引必须一致")
    broker, rows, high_water_mark = SimulatedBroker(config), [], config.initial_cash
    for position, (timestamp, bar) in enumerate(data.iterrows()):
        broker.start_trading_day()
        if position > 0:
            previous_signal = int(signals.iloc[position - 1])
            if previous_signal == 1 and broker.shares == 0:
                broker.buy(timestamp.date(), float(bar["open"]))
            elif previous_signal == -1 and broker.shares > 0:
                broker.sell(timestamp.date(), float(bar["open"]))
        total_equity = broker.equity(float(bar["close"]))
        high_water_mark = max(high_water_mark, total_equity)
        rows.append({"date": timestamp, "cash": broker.cash, "market_value": broker.shares * float(bar["close"]), "total_equity": total_equity, "drawdown": total_equity / high_water_mark - 1})
    return BacktestResult(broker.trades, pd.DataFrame(rows).set_index("date"))
```

在 `src/quant_learning/metrics.py` 写入：

```python
from quant_learning.models import BacktestResult


def calculate_metrics(result: BacktestResult, initial_cash: float) -> dict[str, float | int]:
    curve = result.equity_curve
    final_equity = float(curve["total_equity"].iloc[-1])
    total_return = final_equity / initial_cash - 1
    sells = [trade for trade in result.trades if trade.side == "sell" and trade.status == "filled"]
    return {
        "final_equity": final_equity,
        "total_return": total_return,
        "annualized_return": (1 + total_return) ** (252 / len(curve)) - 1,
        "max_drawdown": float(curve["drawdown"].min()),
        "trade_count": len([trade for trade in result.trades if trade.status == "filled"]),
        "win_rate": sum(trade.realized_pnl > 0 for trade in sells) / len(sells) if sells else 0.0,
    }
```

- [ ] **步骤 4：验证通过。** 运行 `pytest tests/test_backtest.py tests/test_metrics.py -v`，预期 3 个测试通过，其中补充一个卖出 `realized_pnl` 为正的胜率测试。

- [ ] **步骤 5：提交。** 运行 `git add src/quant_learning/backtest.py src/quant_learning/metrics.py tests/test_backtest.py tests/test_metrics.py`，再运行 `git commit -m "feat: add backtest engine and metrics"`。

### 任务 5：实现命令入口和结果文件

**文件：** 创建 `src/quant_learning/main.py`、`tests/test_main.py`、`.gitignore`；修改 `pyproject.toml`。

**接口：** `main(argv: list[str] | None = None) -> int` 成功返回 `0`，可预期输入错误返回 `1` 并输出中文错误。默认使用 `data/sample_a_share.csv` 与 `outputs/`。

- [ ] **步骤 1：先写失败的端到端测试。** 在 `tests/test_main.py` 写入：

```python
from pathlib import Path
from quant_learning.main import main


def test_main_creates_three_outputs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    sample = Path(__file__).parents[1] / "data" / "sample_a_share.csv"
    assert main(["--data", str(sample), "--output-dir", "outputs"]) == 0
    assert (tmp_path / "outputs" / "trades.csv").is_file()
    assert (tmp_path / "outputs" / "equity_curve.csv").is_file()
    assert (tmp_path / "outputs" / "equity_curve.png").is_file()
    assert (tmp_path / "outputs" / "equity_curve.png").stat().st_size > 0
```

- [ ] **步骤 2：验证失败。** 运行 `pytest tests/test_main.py -v`，预期因命令入口不存在而失败。

- [ ] **步骤 3：实现命令入口。** 在 `src/quant_learning/main.py` 写入：

```python
import argparse
import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from quant_learning.backtest import run_backtest
from quant_learning.broker import BrokerConfig
from quant_learning.data import load_market_data
from quant_learning.metrics import calculate_metrics
from quant_learning.strategy import generate_crossover_signals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A 股均线回测学习工具")
    parser.add_argument("--data", type=Path, default=Path("data/sample_a_share.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args(argv)
    try:
        data = load_market_data(args.data)
        config = BrokerConfig()
        result = run_backtest(data, generate_crossover_signals(data), config)
        metrics = calculate_metrics(result, config.initial_cash)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        result.equity_curve.to_csv(args.output_dir / "equity_curve.csv", encoding="utf-8-sig")
        fields = ["date", "side", "quantity", "fill_price", "commission", "stamp_duty", "cash_after", "shares_after", "status", "realized_pnl"]
        with (args.output_dir / "trades.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for trade in result.trades:
                writer.writerow({field: getattr(trade, field) for field in fields})
        figure, axis = plt.subplots(figsize=(10, 5))
        axis.plot(result.equity_curve.index, result.equity_curve["total_equity"])
        axis.set(title="模拟账户总权益", xlabel="日期", ylabel="金额（元）")
        figure.tight_layout()
        figure.savefig(args.output_dir / "equity_curve.png", dpi=150)
        plt.close(figure)
        print(f"初始资金: {config.initial_cash:,.2f} 元")
        print(f"最终权益: {metrics['final_equity']:,.2f} 元")
        print(f"总收益率: {metrics['total_return']:.2%}")
        print(f"年化收益率: {metrics['annualized_return']:.2%}")
        print(f"最大回撤: {metrics['max_drawdown']:.2%}")
        print(f"成交次数: {metrics['trade_count']}")
        print(f"已完成交易胜率: {metrics['win_rate']:.2%}")
        print(f"当前现金: {result.equity_curve['cash'].iloc[-1]:,.2f} 元")
        current_shares = result.trades[-1].shares_after if result.trades else 0
        print(f"当前持仓: {current_shares} 股")
        return 0
    except (FileNotFoundError, ValueError) as error:
        print(f"运行失败: {error}", file=sys.stderr)
        return 1
```

在 `pyproject.toml` 添加：

```toml
[project.scripts]
quant-learning = "quant_learning.main:main"
```

在 `.gitignore` 写入：

```text
__pycache__/
.pytest_cache/
*.egg-info/
.venv/
outputs/
```

- [ ] **步骤 4：验证完整项目。** 运行 `pytest -v`，预期全部通过；再运行 `python -m quant_learning.main`，预期显示中文绩效摘要并在 `outputs/` 生成三份非空文件。

- [ ] **步骤 5：提交。** 运行 `git add .gitignore pyproject.toml src/quant_learning/main.py tests/test_main.py`，再运行 `git commit -m "feat: add learning CLI outputs"`。

## 自检结论

- 数据格式、均线、次日成交、费用、整手、T+1、权益、绩效、错误输出和三份结果文件均有对应任务。
- 跨任务接口只使用已定义的 `load_market_data`、`generate_crossover_signals`、`BrokerConfig`、`SimulatedBroker`、`run_backtest`、`calculate_metrics`、`main`。
- 实施完成后必须确认没有网络调用或真实下单代码路径。
