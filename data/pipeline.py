"""Бүрэн өгөгдлийн pipeline: татах → цэвэрлэх → feature → хуваах."""
import logging
import time
from pathlib import Path

import mlflow
import yaml

from data.clean import process_all
from data.download import download_all, download_macro, get_all_tickers, load_config
from data.features import build_feature_dataset
from data.split import split_and_save

logger = logging.getLogger(__name__)


def run_pipeline(config_path: str = "configs/data_config.yaml") -> list[str]:
    """Дөрвөн алхмат өгөгдлийн pipeline-ийг MLflow бүртгэлтэйгээр ажиллуулна."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(config_path)
    tickers = get_all_tickers(config)
    paths = config["paths"]
    splits_cfg = config["splits"]
    feat_cfg = config["features"]
    quality_cfg = config["quality"]

    with mlflow.start_run(run_name="data_pipeline"):
        mlflow.log_params(
            {
                "num_tickers": len(tickers),
                "start_date": config["data"]["start_date"],
                "end_date": config["data"]["end_date"],
                "lookback_window": feat_cfg["lookback_window"],
            }
        )

        # Алхам 1: Татах
        t0 = time.time()
        logger.info("Step 1: Downloading data")
        download_all(config, paths["raw"])
        download_macro(
            start=config["data"]["start_date"],
            end=config["data"]["end_date"],
            out_dir=paths["raw"],
        )
        mlflow.log_metric("download_seconds", time.time() - t0)

        # Алхам 2: Цэвэрлэх
        t0 = time.time()
        logger.info("━━━ Алхам 2: Өгөгдөл цэвэрлэж байна ━━━")
        valid_tickers = process_all(
            tickers,
            raw_dir=paths["raw"],
            processed_dir=paths["processed"],
            outlier_threshold=feat_cfg["outlier_threshold"],
            min_history_days=quality_cfg["min_history_days"],
            max_missing_pct=quality_cfg["max_missing_pct"],
        )
        mlflow.log_metric("clean_seconds", time.time() - t0)
        mlflow.log_metric("valid_tickers", len(valid_tickers))

        # Алхам 3: Feature engineering
        t0 = time.time()
        logger.info("━━━ Алхам 3: Feature тооцоолж байна ━━━")
        macro_path = str(Path(paths["raw"]) / "macro.parquet")
        build_feature_dataset(
            valid_tickers,
            processed_dir=paths["processed"],
            engineered_dir=paths["engineered"],
            norm_window=feat_cfg["normalization_window"],
            corr_window=feat_cfg["rolling_corr_window"],
            macro_path=macro_path,
        )
        mlflow.log_metric("feature_seconds", time.time() - t0)

        # Алхам 4: Хуваах
        t0 = time.time()
        logger.info("━━━ Алхам 4: Өгөгдөл хуваж байна ━━━")
        split_and_save(
            valid_tickers,
            features_dir=paths["engineered"],
            splits_dir=paths["splits"],
            **splits_cfg,
        )
        mlflow.log_metric("split_seconds", time.time() - t0)

        mlflow.log_param("valid_ticker_list", ",".join(valid_tickers))
        logger.info(f"━━━ Pipeline дууслаа — {len(valid_tickers)} хөрөнгө ━━━")

    return valid_tickers


if __name__ == "__main__":
    run_pipeline()
