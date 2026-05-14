"""yfinance-ээс өгөгдөл татаж raw Parquet файлд хадгалах."""
import logging
from pathlib import Path

import pandas as pd
import yaml
import yfinance as yf

logger = logging.getLogger(__name__)

# Macro economic indicators: VIX, 10Y Treasury yield, 3M T-bill rate
MACRO_TICKERS: dict[str, str] = {
    "^VIX": "vix_raw",
    "^TNX": "yield_10y_raw",
    "^IRX": "yield_3m_raw",
}


def load_config(config_path: str = "configs/data_config.yaml") -> dict:
    """YAML тохиргооны файл уншина."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_all_tickers(config: dict) -> list[str]:
    """Тохиргооноос бүх хөрөнгийн тикерийг нэгтгэнэ."""
    tickers: list[str] = []
    for group in config["assets"].values():
        tickers.extend(group)
    return tickers


def download_ticker(ticker: str, start: str, end: str, interval: str = "1d") -> pd.DataFrame:
    """Нэг тикерийн OHLCV өгөгдлийг yfinance-ээс татна."""
    try:
        df = yf.Ticker(ticker).history(start=start, end=end, interval=interval)
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df
    except Exception as exc:
        logger.warning(f"{ticker}: татахад алдаа гарлаа — {exc}")
        return pd.DataFrame()


def download_all(config: dict, output_dir: str = "data/raw") -> None:
    """Бүх тикерийг татаж Parquet форматаар хадгална (аль хэдийн байвал алгасана)."""
    tickers = get_all_tickers(config)
    start = config["data"]["start_date"]
    end = config["data"]["end_date"]
    interval = config["data"]["interval"]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for ticker in tickers:
        out_path = out / f"{ticker}.parquet"
        if out_path.exists():
            logger.info(f"{ticker}: аль хэдийн татагдсан — алгасав")
            continue
        logger.info(f"{ticker}: татаж байна...")
        df = download_ticker(ticker, start, end, interval)
        if df.empty:
            logger.warning(f"{ticker}: хоосон өгөгдөл, хадгалсангүй")
            continue
        df.to_parquet(out_path)
        logger.info(f"{ticker}: {len(df)} мөр → {out_path}")


def download_macro(start: str, end: str, out_dir: str = "data/raw") -> pd.DataFrame:
    """VIX, 10Y Treasury болон 3M T-bill өгөгдлийг yfinance-ээс татна."""
    out_path = Path(out_dir) / "macro.parquet"
    if out_path.exists():
        logger.info("macro: аль хэдийн татагдсан — алгасав")
        return pd.read_parquet(out_path)

    frames: dict[str, pd.Series] = {}
    for ticker, col_name in MACRO_TICKERS.items():
        df = download_ticker(ticker, start, end)
        if not df.empty:
            frames[col_name] = df["Close"]
        else:
            logger.warning(f"{ticker}: хоосон өгөгдөл — алгасав")

    if not frames:
        logger.warning("macro: бүх тикер хоосон, хадгалсангүй")
        return pd.DataFrame()

    macro_df = pd.DataFrame(frames).ffill().bfill()
    macro_df.to_parquet(out_path)
    logger.info(f"macro: {len(macro_df)} мөр, {len(frames)} багана → {out_path}")
    return macro_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    download_all(cfg)
