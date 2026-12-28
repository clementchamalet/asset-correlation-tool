import numpy as np
import pandas as pd
import pytest

from correlation import load_close, load_prices, log_returns, p_values, partial_correlation, rolling_pairs


@pytest.fixture
def returns() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    common = rng.normal(size=500)
    data = {"A": common + rng.normal(size=500), "B": common + rng.normal(size=500), "C": rng.normal(size=500)}
    return pd.DataFrame(data, index=pd.date_range("2024-01-01", periods=500))


def test_metatrader_file_with_unnamed_spread(tmp_path):
    f = tmp_path / "EURUSD.csv"
    f.write_text("Time\tOpen\tHigh\tLow\tClose\tVolume\r\n2024-01-01 12:00:00\t1.1\t1.4\t1.0\t1.2\t3568\t8\r\n")
    prices = load_close(f)
    assert prices.name == "EURUSD" and prices.index[0] == pd.Timestamp("2024-01-01 12:00") and prices.iloc[0] == 1.2


def test_file_without_header(tmp_path):
    f = tmp_path / "X.csv"
    f.write_text("2024-01-01,1,4,0,2,100\n2024-01-02,2,5,1,3,100\n")
    assert load_close(f).tolist() == [2, 3]


def test_unreadable_date_is_an_error(tmp_path):
    f = tmp_path / "X.csv"
    f.write_text("Time,Close\n2024-01-01,1\noops,2\n")
    with pytest.raises(ValueError, match="1 unreadable date"):
        load_close(f)


def test_only_common_timestamps_are_kept(tmp_path):
    (tmp_path / "A.csv").write_text("Time,Close\n" + "".join(f"2024-01-0{d},{d}\n" for d in range(1, 7)))
    (tmp_path / "B.csv").write_text("Time,Close\n" + "".join(f"2024-01-0{d},{d}\n" for d in range(3, 9)))
    (tmp_path / "._A.csv").write_bytes(b"\x00\x05\x16\x07")
    prices = load_prices([tmp_path])
    assert list(prices) == ["A", "B"] and len(prices) == 4
    assert np.allclose(log_returns(prices)["A"], log_returns(prices)["B"])


def test_p_values_follow_the_method(returns):
    pearson, kendall = p_values(returns, "pearson"), p_values(returns, "kendall")
    assert pearson.loc["A", "B"] < 1e-6 < pearson.loc["A", "C"]
    assert pearson.loc["A", "C"] != kendall.loc["A", "C"]


def test_partial_correlation_removes_a_common_driver(returns):
    driver = pd.Series(np.random.default_rng(1).normal(size=500), index=returns.index)
    x = pd.DataFrame({"X": driver + returns["C"] / 2, "Y": driver + returns["A"] / 4, "Z": driver})
    assert x.corr().loc["X", "Y"] > 0.7 and abs(partial_correlation(x).loc["X", "Y"]) < 0.1


def test_rolling_pairs_are_labelled_with_their_own_values(returns):
    rolling = rolling_pairs(returns, 50)
    assert list(rolling) == ["A-B", "A-C", "B-C"]
    assert np.isclose(rolling["B-C"].iloc[-1], returns[["B", "C"]].tail(50).corr().iloc[0, 1])
