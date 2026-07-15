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
