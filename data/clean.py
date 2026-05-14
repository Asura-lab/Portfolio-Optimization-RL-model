"""Raw өгөгдлийг цэвэрлэж processed хавтасанд хадгалах."""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PRICE_COLS = ["Open", "High", "Low", "Close"]


def clean_ticker(df: pd.DataFrame, ticker: str, outlier_threshold: float = 0.20) -> pd.DataFrame:
    """Давтагдсан огноо, алга болсон утга, гажуудлыг засна."""
    df = df.copy()
    df = df[~df.index.duplicated(keep="first")].sort_index()

    # Үнийн баганад forward fill (хамгийн ихдээ 3 өдөр)
    df[PRICE_COLS] = df[PRICE_COLS].ffill(limit=3)
    df["Volume"] = df["Volume"].fillna(0)

    # Close байхгүй мөрийг хасна
    df = df.dropna(subset=["Close"])

    # 20%-иас их нэг өдрийн хөдөлгөөнийг бүртгэнэ
    big_moves = df["Close"].pct_change().abs() > outlier_threshold
    if big_moves.any():
        logger.warning(
            f"{ticker}: {big_moves.sum()} өдөр {outlier_threshold*100:.0f}%+ хөдөлгөөн илэрлээ"
        )

    return df


def validate_quality(df: pd.DataFrame, ticker: str, max_missing_pct: float = 0.01) -> bool:
    """Өгөгдлийн чанарын шалгалт хийнэ."""
    missing_pct = df.isna().mean().max()
    if missing_pct > max_missing_pct:
        logger.warning(f"{ticker}: алга болсон утгын хувь {missing_pct:.2%} > {max_missing_pct:.2%}")
        return False
    if not df.index.is_monotonic_increasing:
        logger.warning(f"{ticker}: огноо дараалалгүй байна")
        return False
    return True


def process_all(
    tickers: list[str],
    raw_dir: str = "data/raw",
    processed_dir: str = "data/processed",
    outlier_threshold: float = 0.20,
    min_history_days: int = 252,
    max_missing_pct: float = 0.01,
) -> list[str]:
    """Бүх тикерийг цэвэрлэж processed хавтасанд хадгална, хүчинтэй тикерийн жагсаалт буцаана."""
    out = Path(processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    valid: list[str] = []

    for ticker in tickers:
        raw_path = Path(raw_dir) / f"{ticker}.parquet"
        if not raw_path.exists():
            logger.warning(f"{ticker}: raw өгөгдөл олдсонгүй — алгасав")
            continue

        df = pd.read_parquet(raw_path)
        df = clean_ticker(df, ticker, outlier_threshold)

        if len(df) < min_history_days:
            logger.warning(f"{ticker}: түүх хэтэрхий богино ({len(df)} өдөр) — хасав")
            continue

        if not validate_quality(df, ticker, max_missing_pct):
            continue

        df.to_parquet(out / f"{ticker}.parquet")
        valid.append(ticker)
        logger.info(f"{ticker}: {len(df)} мөр цэвэрлэж хадгаллаа")

    logger.info(f"Нийт хүчинтэй хөрөнгө: {len(valid)}/{len(tickers)}")
    return valid
