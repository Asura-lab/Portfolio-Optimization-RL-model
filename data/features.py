"""Техник үзүүлэлт болон feature engineering хийх модуль."""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import ta.momentum as ta_mom
import ta.trend as ta_trend
import ta.volatility as ta_vol

logger = logging.getLogger(__name__)


def rolling_zscore(series: pd.Series, window: int = 252) -> pd.Series:
    """Rolling Z-score нормализаци — зөвхөн өнгөрсөн өгөгдлийг ашиглана (data leakage-гүй)."""
    min_p = max(window // 2, 30)
    roll_mean = series.rolling(window, min_periods=min_p).mean()
    roll_std = series.rolling(window, min_periods=min_p).std()
    return (series - roll_mean) / (roll_std + 1e-8)


def compute_returns(df: pd.DataFrame, windows: list[int] = [5, 10, 20]) -> pd.DataFrame:
    """N өдрийн rolling буцаалт тооцоолно."""
    close = df["Close"]
    return pd.DataFrame(
        {f"return_{w}d": close.pct_change(w) for w in windows},
        index=df.index,
    )


def compute_volatility(df: pd.DataFrame, windows: list[int] = [5, 10, 20]) -> pd.DataFrame:
    """N өдрийн rolling volatility (өдрийн өгөөжийн std) тооцоолно."""
    daily_ret = df["Close"].pct_change()
    return pd.DataFrame(
        {f"vol_{w}d": daily_ret.rolling(w).std() for w in windows},
        index=df.index,
    )


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """RSI, MACD, Bollinger, ATR, MA, Momentum техник үзүүлэлтүүд тооцоолно."""
    close, high, low = df["Close"], df["High"], df["Low"]
    result: dict[str, pd.Series] = {}

    # RSI (14)
    result["rsi_14"] = ta_mom.RSIIndicator(close, window=14).rsi()

    # MACD (12, 26, 9)
    macd = ta_trend.MACD(close, window_slow=26, window_fast=12, window_sign=9)
    result["macd"] = macd.macd()
    result["macd_signal"] = macd.macd_signal()
    result["macd_hist"] = macd.macd_diff()

    # Bollinger Bands (20, 2σ)
    bb = ta_vol.BollingerBands(close, window=20, window_dev=2)
    result["bb_upper"] = bb.bollinger_hband()
    result["bb_mid"] = bb.bollinger_mavg()
    result["bb_lower"] = bb.bollinger_lband()
    result["bb_width"] = bb.bollinger_wband()
    result["bb_position"] = bb.bollinger_pband()

    # ATR (14) — үнэд нормализаци хийсэн
    atr = ta_vol.AverageTrueRange(high, low, close, window=14).average_true_range()
    result["atr_14"] = atr / (close + 1e-8)

    # Moving Averages + үнэтэй харьцуулсан зай
    for period in [50, 200]:
        sma = ta_trend.SMAIndicator(close, window=period).sma_indicator()
        result[f"sma_{period}"] = sma
        result[f"dist_sma_{period}"] = close / (sma + 1e-8) - 1

    # Momentum (3, 6, 12 сар ≈ 63, 126, 252 өдөр)
    for months, days in [(3, 63), (6, 126), (12, 252)]:
        result[f"momentum_{months}m"] = close.pct_change(days)

    # 52 долоо хоногийн дотор байрлал
    high_52w = close.rolling(252).max()
    low_52w = close.rolling(252).min()
    result["52w_high_dist"] = close / (high_52w + 1e-8) - 1
    result["52w_position"] = (close - low_52w) / (high_52w - low_52w + 1e-8)

    return pd.DataFrame(result, index=df.index)


def compute_features_for_ticker(
    df: pd.DataFrame,
    norm_window: int = 252,
    normalize: bool = True,
) -> pd.DataFrame:
    """Нэг тикерийн бүх feature-ийг тооцоолж, rolling Z-score-оор нормализаци хийнэ."""
    parts = [
        compute_returns(df),
        compute_volatility(df),
        compute_technical_indicators(df),
    ]
    features = pd.concat(parts, axis=1)

    if normalize:
        for col in features.columns:
            features[col] = rolling_zscore(features[col], window=norm_window)

    return features


def build_macro_features(
    macro_df: pd.DataFrame,
    norm_window: int = 252,
) -> pd.DataFrame:
    """VIX болон yield curve-ийн macro feature-ийг тооцоолж нормализаци хийнэ."""
    result: dict[str, pd.Series] = {}

    if "vix_raw" in macro_df.columns:
        vix = macro_df["vix_raw"]
        result["vix"] = rolling_zscore(vix, norm_window)
        result["vix_change_20d"] = rolling_zscore(vix.diff(20), norm_window)

    if "yield_10y_raw" in macro_df.columns:
        y10 = macro_df["yield_10y_raw"]
        result["yield_10y"] = rolling_zscore(y10, norm_window)
        # Positive = rising rates environment; negative = falling rates
        result["rate_trend_60d"] = rolling_zscore(y10.diff(60), norm_window)

    if "yield_10y_raw" in macro_df.columns and "yield_3m_raw" in macro_df.columns:
        spread = macro_df["yield_10y_raw"] - macro_df["yield_3m_raw"]
        result["yield_spread"] = rolling_zscore(spread, norm_window)
        result["yield_spread_change_20d"] = rolling_zscore(spread.diff(20), norm_window)

    return pd.DataFrame(result, index=macro_df.index)


def compute_cross_correlation(
    tickers: list[str],
    processed_dir: str = "data/processed",
    window: int = 60,
) -> pd.DataFrame:
    """60 өдрийн rolling хосолсон корреляцийн матрицийг хавтгайлж буцаана."""
    prices: dict[str, pd.Series] = {}
    for ticker in tickers:
        path = Path(processed_dir) / f"{ticker}.parquet"
        if path.exists():
            prices[ticker] = pd.read_parquet(path)["Close"]

    if len(prices) < 2:
        return pd.DataFrame()

    price_df = pd.DataFrame(prices)
    returns = price_df.pct_change()
    result: dict[str, pd.Series] = {}

    cols = list(price_df.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            t1, t2 = cols[i], cols[j]
            result[f"corr_{t1}_{t2}"] = returns[t1].rolling(window).corr(returns[t2])

    return pd.DataFrame(result, index=price_df.index)


def build_feature_dataset(
    tickers: list[str],
    processed_dir: str = "data/processed",
    engineered_dir: str = "data/engineered",
    norm_window: int = 252,
    corr_window: int = 60,
    macro_path: str | None = "data/raw/macro.parquet",
) -> None:
    """Бүх тикерийн feature-ийг тооцоолж engineered хавтасанд хадгална."""
    out = Path(engineered_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Macro features нэг удаа ачаалж бүх тикерт нэмнэ
    macro_features: pd.DataFrame | None = None
    if macro_path and Path(macro_path).exists():
        macro_df = pd.read_parquet(macro_path)
        macro_features = build_macro_features(macro_df, norm_window=norm_window)
        logger.info(f"Macro features: {macro_features.shape[1]} bagana achaalav")
    else:
        logger.info("Macro features: oldsonguyi — zuruu 25 feature ashiglana")

    for ticker in tickers:
        path = Path(processed_dir) / f"{ticker}.parquet"
        if not path.exists():
            logger.warning(f"{ticker}: processed data oldsongui — algasav")
            continue
        df = pd.read_parquet(path)
        features = compute_features_for_ticker(df, norm_window=norm_window)

        if macro_features is not None:
            # Date index-aar left join — stock trading days дээр macro align хийнэ
            joined = features.join(macro_features, how="left")
            joined[macro_features.columns] = joined[macro_features.columns].ffill()
            features = joined

        features.to_parquet(out / f"{ticker}.parquet")
        logger.info(f"{ticker}: {features.shape[1]} feature toolollood")

    # Хосолсон корреляц
    corr_df = compute_cross_correlation(tickers, processed_dir, window=corr_window)
    if not corr_df.empty:
        corr_df.to_parquet(out / "_cross_correlation.parquet")
        logger.info(f"Correlation: {corr_df.shape[1]} khos toolollood")
