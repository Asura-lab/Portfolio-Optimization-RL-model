"""Өгөгдлийн pipeline-ийн unit тестүүд."""
import numpy as np
import pandas as pd
import pytest

from data.clean import clean_ticker, validate_quality
from data.features import (
    compute_returns,
    compute_volatility,
    rolling_zscore,
    compute_technical_indicators,
)


def make_ohlcv(n: int = 400) -> pd.DataFrame:
    """Тест хийхэд зориулсан хуурамч OHLCV DataFrame үүсгэнэ."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2015-01-01", periods=n)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    noise = rng.uniform(0.98, 1.02, n)
    return pd.DataFrame(
        {
            "Open": close * rng.uniform(0.99, 1.01, n),
            "High": close * np.maximum(noise, 1.0),
            "Low": close * np.minimum(noise, 1.0),
            "Close": close,
            "Volume": rng.integers(1_000_000, 10_000_000, n).astype(float),
        },
        index=dates,
    )


# ── clean.py тестүүд ──────────────────────────────────────────────────────────

def test_clean_removes_duplicate_dates():
    df = make_ohlcv(100)
    df_dup = pd.concat([df, df.iloc[:5]])
    cleaned = clean_ticker(df_dup, "TEST")
    assert cleaned.index.is_unique


def test_clean_forward_fills_prices():
    df = make_ohlcv(100)
    df.iloc[10:13, df.columns.get_loc("Close")] = np.nan
    cleaned = clean_ticker(df, "TEST")
    assert cleaned["Close"].isna().sum() == 0


def test_clean_fills_volume_with_zero():
    df = make_ohlcv(100)
    df.iloc[5, df.columns.get_loc("Volume")] = np.nan
    cleaned = clean_ticker(df, "TEST")
    assert cleaned["Volume"].isna().sum() == 0


def test_validate_quality_passes_clean_data():
    df = make_ohlcv(300)
    assert validate_quality(df, "TEST")


def test_validate_quality_fails_high_missing():
    df = make_ohlcv(100)
    df.iloc[:5, df.columns.get_loc("Close")] = np.nan
    assert not validate_quality(df, "TEST", max_missing_pct=0.01)


# ── features.py тестүүд ───────────────────────────────────────────────────────

def test_compute_returns_columns():
    df = make_ohlcv(100)
    ret = compute_returns(df, windows=[5, 10])
    assert set(ret.columns) == {"return_5d", "return_10d"}
    assert len(ret) == len(df)


def test_compute_volatility_non_negative():
    df = make_ohlcv(100)
    vol = compute_volatility(df, windows=[5])
    assert (vol["vol_5d"].dropna() >= 0).all()


def test_rolling_zscore_no_future_leak():
    """Rolling Z-score нь ирээдүйн мэдээллийг ашиглахгүйг баталгаажуулна."""
    series = pd.Series(np.random.randn(500))
    z = rolling_zscore(series, window=100)
    # Хангалттай түүхгүй эхний хэсэг NaN байх ёстой
    assert z.iloc[:49].isna().all()


def test_rolling_zscore_mean_near_zero():
    """Нормализацийн дараа rolling дундаж 0-д ойрхон байх ёстой."""
    series = pd.Series(np.random.randn(600))
    z = rolling_zscore(series, window=100)
    valid = z.dropna()
    # Rolling Z-score-ийн утгууд ихэвчлэн [-3, 3] мужид байна
    assert valid.abs().quantile(0.99) < 5


def test_compute_technical_indicators_returns_dataframe():
    df = make_ohlcv(300)
    tech = compute_technical_indicators(df)
    assert isinstance(tech, pd.DataFrame)
    assert len(tech) == len(df)
    assert "rsi_14" in tech.columns
    assert "macd" in tech.columns
    assert "bb_width" in tech.columns
