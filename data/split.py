"""Цаг хугацааны цуваан өгөгдлийг train/val/test-д хуваах."""
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

SPLITS = {
    "train": ("train_start", "train_end"),
    "val": ("val_start", "val_end"),
    "test": ("test_start", "test_end"),
}


def split_and_save(
    tickers: list[str],
    features_dir: str = "data/engineered",
    splits_dir: str = "data/splits",
    train_start: str = "2010-01-01",
    train_end: str = "2018-12-31",
    val_start: str = "2019-01-01",
    val_end: str = "2020-12-31",
    test_start: str = "2021-01-01",
    test_end: str = "2024-12-31",
) -> None:
    """Feature өгөгдлийг огноогоор хуваан splits хавтасанд хадгална."""
    ranges = {
        "train": (train_start, train_end),
        "val": (val_start, val_end),
        "test": (test_start, test_end),
    }

    for split_name in ranges:
        (Path(splits_dir) / split_name).mkdir(parents=True, exist_ok=True)

    for ticker in tickers:
        path = Path(features_dir) / f"{ticker}.parquet"
        if not path.exists():
            logger.warning(f"{ticker}: engineered өгөгдөл олдсонгүй — алгасав")
            continue

        df = pd.read_parquet(path)
        for split_name, (start, end) in ranges.items():
            subset = df.loc[start:end].dropna()
            out_path = Path(splits_dir) / split_name / f"{ticker}.parquet"
            subset.to_parquet(out_path)
            logger.info(f"{ticker}/{split_name}: {len(subset)} мөр хадгаллаа")

    # Хосолсон корреляцийг мөн хуваана
    corr_path = Path(features_dir) / "_cross_correlation.parquet"
    if corr_path.exists():
        corr_df = pd.read_parquet(corr_path)
        for split_name, (start, end) in ranges.items():
            subset = corr_df.loc[start:end].dropna()
            subset.to_parquet(Path(splits_dir) / split_name / "_cross_correlation.parquet")

    logger.info("Өгөгдлийн хуваалт дууслаа")
