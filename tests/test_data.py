from pathlib import Path

import pandas as pd
import pytest

from quant_learning.data import load_market_data


def test_load_market_data_rejects_out_of_order_dates(tmp_path: Path) -> None:
    path = tmp_path / "prices.csv"
    path.write_text(
        "date,open,high,low,close,volume\n"
        "2024-01-03,11,12,10,11.5,1000\n"
        "2024-01-02,10,11,9,10.5,900\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="日期必须按升序排列"):
        load_market_data(path)


def test_load_market_data_rejects_missing_column(tmp_path: Path) -> None:
    path = tmp_path / "prices.csv"
    path.write_text(
        "date,open,high,low,close\n2024-01-02,10,11,9,10\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="缺少列: volume"):
        load_market_data(path)


def test_load_market_data_rejects_non_positive_price(tmp_path: Path) -> None:
    path = tmp_path / "prices.csv"
    path.write_text(
        "date,open,high,low,close,volume\n2024-01-02,0,11,9,10,900\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="价格必须为有限的正数"):
        load_market_data(path)


def test_load_market_data_rejects_blank_date(tmp_path: Path) -> None:
    path = tmp_path / "prices.csv"
    path.write_text(
        "date,open,high,low,close,volume\n,10,11,9,10,900\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="日期不能为空"):
        load_market_data(path)


def test_load_market_data_rejects_blank_price(tmp_path: Path) -> None:
    path = tmp_path / "prices.csv"
    path.write_text(
        "date,open,high,low,close,volume\n2024-01-02,,11,9,10,900\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="价格必须为有限的正数"):
        load_market_data(path)
