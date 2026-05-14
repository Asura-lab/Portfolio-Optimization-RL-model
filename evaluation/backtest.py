"""Backtesting: RL агент болон benchmark стратегиудыг ажиллуулж харьцуулна."""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from envs.portfolio_env import PortfolioEnv
from evaluation.metrics import compute_metrics

logger = logging.getLogger(__name__)


# ── Өгөгдөл ачаалах ─────────────────────────────────────────────────────────────

def _load_prices(
    tickers: list[str],
    split: str,
    splits_dir: str = "data/splits",
    processed_dir: str = "data/processed",
) -> pd.DataFrame:
    """Split-ийн огноонд тохирсон closing price цуваа ачаална."""
    ref = pd.read_parquet(Path(splits_dir) / split / f"{tickers[0]}.parquet")
    split_dates = ref.index

    prices = {
        t: pd.read_parquet(Path(processed_dir) / f"{t}.parquet")["Close"]
        for t in tickers
    }
    return pd.DataFrame(prices).reindex(split_dates).ffill().dropna()


def _split_episode_length(
    tickers: list[str],
    split: str,
    lookback: int,
    splits_dir: str,
) -> int:
    """Split-д байгаа бүх өгөгдлийг ашиглах episode_length тооцоолно."""
    df = pd.read_parquet(Path(splits_dir) / split / f"{tickers[0]}.parquet")
    return max(len(df) - lookback - 1, 1)


# ── RL Агент ─────────────────────────────────────────────────────────────────────

def run_agent(
    model,
    tickers: list[str],
    split: str = "test",
    lookback: int = 20,
    simple_features: bool = True,
    splits_dir: str = "data/splits",
    processed_dir: str = "data/processed",
    initial_capital: float = 1_000_000.0,
) -> tuple[pd.Series, pd.DataFrame]:
    """Trained агентийг split дээр deterministic горимд ажиллуулна."""
    ep_len = _split_episode_length(tickers, split, lookback, splits_dir)
    env = PortfolioEnv(
        tickers=tickers,
        split=split,
        lookback=lookback,
        episode_length=ep_len,
        simple_features=simple_features,
        random_start=False,
        splits_dir=splits_dir,
        processed_dir=processed_dir,
        initial_capital=initial_capital,
    )
    obs, _ = env.reset()
    values = [env.initial_capital]
    weights_log: list[np.ndarray] = []

    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        values.append(info["portfolio_value"])
        weights_log.append(info["weights"])

    env.close()
    dates = env._dates[env.lookback : env.lookback + len(values)]
    portfolio = pd.Series(values, index=dates[: len(values)], name="RL Agent")
    weights_df = pd.DataFrame(
        weights_log,
        columns=tickers + ["CASH"],
        index=dates[1 : len(values)],
    )
    logger.info(f"RL Agent backtest дууслаа: {len(values)} өдөр")
    return portfolio, weights_df


# ── Benchmark стратегиуд ─────────────────────────────────────────────────────────

def buy_and_hold(
    tickers: list[str],
    split: str = "test",
    splits_dir: str = "data/splits",
    processed_dir: str = "data/processed",
    initial_capital: float = 1_000_000.0,
) -> pd.Series:
    """Тэгш жинтэй, дахин тэнцвэрт оруулалгүй Buy & Hold стратеги."""
    prices = _load_prices(tickers, split, splits_dir, processed_dir)
    w = np.ones(len(tickers)) / len(tickers)
    portfolio = (prices / prices.iloc[0] * (initial_capital * w)).sum(axis=1)
    return portfolio.rename("Buy & Hold")


def equal_weight_monthly(
    tickers: list[str],
    split: str = "test",
    splits_dir: str = "data/splits",
    processed_dir: str = "data/processed",
    initial_capital: float = 1_000_000.0,
) -> pd.Series:
    """Сар бүр тэгш жингээр дахин тэнцвэрт байдалд оруулах стратеги."""
    prices = _load_prices(tickers, split, splits_dir, processed_dir)
    n = len(tickers)
    w = np.ones(n) / n
    values = [initial_capital]
    v = initial_capital

    for i in range(1, len(prices)):
        if prices.index[i].month != prices.index[i - 1].month:
            w = np.ones(n) / n  # дахин тэнцвэрт
        day_ret = float(np.dot(w, prices.iloc[i].values / prices.iloc[i - 1].values - 1))
        v *= 1 + day_ret
        # drift шинэчлэх
        w = w * (prices.iloc[i].values / prices.iloc[i - 1].values)
        w /= w.sum() + 1e-8
        values.append(v)

    return pd.Series(values, index=prices.index, name="Equal Weight")


def markowitz_strategy(
    tickers: list[str],
    split: str = "test",
    splits_dir: str = "data/splits",
    processed_dir: str = "data/processed",
    initial_capital: float = 1_000_000.0,
    rebalance_months: int = 6,
    rf: float = 0.02,
    min_history: int = 252,
) -> pd.Series:
    """6 сар тутам Maximum Sharpe portfolio-оор дахин тэнцвэрт оруулах стратеги."""
    prices = _load_prices(tickers, split, splits_dir, processed_dir)
    returns = prices.pct_change().dropna()
    n = len(tickers)
    w = np.ones(n) / n
    values = [initial_capital]
    v = initial_capital
    last_month = -1

    for i in range(1, len(prices)):
        month = prices.index[i].month
        year = prices.index[i].year
        rebalance_key = year * 12 + month

        if (rebalance_key - last_month) >= rebalance_months and i >= min_history:
            hist = returns.iloc[:i]
            w = _max_sharpe_weights(hist.values, rf, n)
            last_month = rebalance_key

        day_ret = float(np.dot(w, prices.iloc[i].values / prices.iloc[i - 1].values - 1))
        v *= 1 + day_ret
        w = w * (prices.iloc[i].values / prices.iloc[i - 1].values)
        w /= w.sum() + 1e-8
        values.append(v)

    return pd.Series(values, index=prices.index, name="Markowitz")


def _max_sharpe_weights(returns: np.ndarray, rf: float, n: int) -> np.ndarray:
    """Maximum Sharpe ratio portfolio weights (scipy SLSQP)."""
    mu = returns.mean(axis=0) * 252
    sigma = np.cov(returns.T) * 252

    def neg_sharpe(w: np.ndarray) -> float:
        ret = np.dot(w, mu)
        vol = np.sqrt(np.dot(w, sigma @ w) + 1e-10)
        return -(ret - rf) / vol

    result = minimize(
        neg_sharpe,
        np.ones(n) / n,
        bounds=[(0.0, 1.0)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
        method="SLSQP",
        options={"maxiter": 200},
    )
    return result.x if result.success else np.ones(n) / n


# ── Нэгтгэсэн харьцуулалт ────────────────────────────────────────────────────────

def compare_all(
    model,
    tickers: list[str],
    split: str = "test",
    lookback: int = 20,
    simple_features: bool = True,
    splits_dir: str = "data/splits",
    processed_dir: str = "data/processed",
    rf: float = 0.02,
) -> tuple[pd.DataFrame, dict[str, pd.Series], pd.DataFrame]:
    """
    RL агент болон бүх benchmark-ийг ажиллуулж харьцуулсан тайлан гаргана.

    Returns:
        metrics_df  — DataFrame: strategy × metric
        equity_dict — dict: strategy name → portfolio value Series
        weights_df  — DataFrame: RL агентийн жингийн түүх
    """
    equity: dict[str, pd.Series] = {}

    logger.info("RL Agent ажиллуулж байна...")
    agent_values, weights_df = run_agent(
        model, tickers, split=split, lookback=lookback,
        simple_features=simple_features, splits_dir=splits_dir, processed_dir=processed_dir,
    )
    equity["RL Agent"] = agent_values

    logger.info("Buy & Hold тооцоолж байна...")
    equity["Buy & Hold"] = buy_and_hold(tickers, split, splits_dir, processed_dir)

    logger.info("Equal Weight тооцоолж байна...")
    equity["Equal Weight"] = equal_weight_monthly(tickers, split, splits_dir, processed_dir)

    logger.info("Markowitz тооцоолж байна...")
    equity["Markowitz"] = markowitz_strategy(tickers, split, splits_dir, processed_dir, rf=rf)

    benchmark = equity["Buy & Hold"]
    metrics_rows = {}
    for name, values in equity.items():
        metrics_rows[name] = compute_metrics(values, benchmark=benchmark, rf=rf)

    metrics_df = pd.DataFrame(metrics_rows).T
    logger.info("Харьцуулалт дууслаа")
    return metrics_df, equity, weights_df
