import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path


def configure_matplotlib_cache() -> Path:
    configured_path = os.environ.get("MPLCONFIGDIR")
    if configured_path:
        return Path(configured_path)

    cache_path = Path(tempfile.gettempdir()) / "quant-learning-matplotlib"
    cache_path.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache_path)
    return cache_path


configure_matplotlib_cache()

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from quant_learning.backtest import run_backtest
from quant_learning.broker import BrokerConfig
from quant_learning.data import load_market_data
from quant_learning.metrics import calculate_metrics
from quant_learning.strategy import generate_crossover_signals

TRADE_FIELDS = [
    "date",
    "side",
    "quantity",
    "fill_price",
    "commission",
    "stamp_duty",
    "cash_after",
    "shares_after",
    "status",
    "realized_pnl",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A 股均线回测学习工具")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/sample_a_share.csv"),
        help="日线 CSV 文件路径",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="结果输出目录",
    )
    return parser


def write_trades(path: Path, trades: list) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=TRADE_FIELDS)
        writer.writeheader()
        for trade in trades:
            writer.writerow({field: getattr(trade, field) for field in TRADE_FIELDS})


def write_chart(path: Path, equity_curve) -> None:
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(equity_curve.index, equity_curve["total_equity"], color="#176b45")
    axis.set_title("Simulated Account Equity")
    axis.set_xlabel("Date")
    axis.set_ylabel("CNY")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        data = load_market_data(args.data)
        signals = generate_crossover_signals(data)
        config = BrokerConfig()
        result = run_backtest(data, signals, config)
        metrics = calculate_metrics(result, config.initial_cash)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_trades(args.output_dir / "trades.csv", result.trades)
        result.equity_curve.to_csv(
            args.output_dir / "equity_curve.csv",
            encoding="utf-8-sig",
        )
        write_chart(args.output_dir / "equity_curve.png", result.equity_curve)

        current_cash = float(result.equity_curve["cash"].iloc[-1])
        current_shares = result.trades[-1].shares_after if result.trades else 0
        print(f"初始资金: {config.initial_cash:,.2f} 元")
        print(f"最终权益: {metrics['final_equity']:,.2f} 元")
        print(f"总收益率: {metrics['total_return']:.2%}")
        print(f"年化收益率: {metrics['annualized_return']:.2%}")
        print(f"最大回撤: {metrics['max_drawdown']:.2%}")
        print(f"成交次数: {metrics['trade_count']}")
        print(f"已完成交易胜率: {metrics['win_rate']:.2%}")
        print(f"当前现金: {current_cash:,.2f} 元")
        print(f"当前持仓: {current_shares} 股")
        return 0
    except (FileNotFoundError, ValueError) as error:
        print(f"运行失败: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
