import os
from pathlib import Path

from quant_learning.main import configure_matplotlib_cache, main


def test_configure_matplotlib_cache_uses_writable_temp_directory(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    monkeypatch.setattr("quant_learning.main.tempfile.gettempdir", lambda: str(tmp_path))

    cache_path = configure_matplotlib_cache()

    assert cache_path == tmp_path / "quant-learning-matplotlib"
    assert cache_path.is_dir()
    assert cache_path == Path(os.environ["MPLCONFIGDIR"])


def test_main_creates_three_outputs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    sample = Path(__file__).parents[1] / "data" / "sample_a_share.csv"

    assert main(["--data", str(sample), "--output-dir", "outputs"]) == 0

    for name in ("trades.csv", "equity_curve.csv", "equity_curve.png"):
        output = tmp_path / "outputs" / name
        assert output.is_file()
        assert output.stat().st_size > 0
