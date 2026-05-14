"""Backtest модулийн тестүүд — benchmark стратегиуд болон агентийн бүтцийг шалгана."""
import numpy as np
import pandas as pd
import pytest

from evaluation.backtest import (
    _load_prices,
    _max_sharpe_weights,
    buy_and_hold,
    equal_weight_monthly,
)

TEST_TICKERS = ["AAPL", "MSFT", "SPY"]
SPLIT = "test"


# ── _load_prices ─────────────────────────────────────────────────────────────────

def test_load_prices_shape():
    prices = _load_prices(TEST_TICKERS, SPLIT)
    assert prices.shape[1] == len(TEST_TICKERS)
    assert len(prices) > 0


def test_load_prices_no_nan():
    prices = _load_prices(TEST_TICKERS, SPLIT)
    assert not prices.isna().any().any()


def test_load_prices_columns():
    prices = _load_prices(TEST_TICKERS, SPLIT)
    assert list(prices.columns) == TEST_TICKERS


# ── buy_and_hold ─────────────────────────────────────────────────────────────────

def test_buy_and_hold_length():
    portfolio = buy_and_hold(TEST_TICKERS, SPLIT)
    prices = _load_prices(TEST_TICKERS, SPLIT)
    assert len(portfolio) == len(prices)


def test_buy_and_hold_starts_at_capital():
    portfolio = buy_and_hold(TEST_TICKERS, SPLIT, initial_capital=1_000_000.0)
    assert abs(portfolio.iloc[0] - 1_000_000.0) < 1.0


def test_buy_and_hold_all_positive():
    portfolio = buy_and_hold(TEST_TICKERS, SPLIT)
    assert (portfolio > 0).all()


def test_buy_and_hold_returns_series():
    portfolio = buy_and_hold(TEST_TICKERS, SPLIT)
    assert isinstance(portfolio, pd.Series)


# ── equal_weight_monthly ─────────────────────────────────────────────────────────

def test_equal_weight_length():
    portfolio = equal_weight_monthly(TEST_TICKERS, SPLIT)
    prices = _load_prices(TEST_TICKERS, SPLIT)
    assert len(portfolio) == len(prices)


def test_equal_weight_starts_at_capital():
    portfolio = equal_weight_monthly(TEST_TICKERS, SPLIT, initial_capital=1_000_000.0)
    assert abs(portfolio.iloc[0] - 1_000_000.0) < 1.0


def test_equal_weight_all_positive():
    portfolio = equal_weight_monthly(TEST_TICKERS, SPLIT)
    assert (portfolio > 0).all()


def test_equal_weight_returns_series():
    portfolio = equal_weight_monthly(TEST_TICKERS, SPLIT)
    assert isinstance(portfolio, pd.Series)


# ── _max_sharpe_weights ──────────────────────────────────────────────────────────

def test_max_sharpe_weights_sum_to_one():
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0005, 0.01, (300, 3))
    w = _max_sharpe_weights(returns, rf=0.02, n=3)
    assert abs(w.sum() - 1.0) < 1e-5


def test_max_sharpe_weights_non_negative():
    rng = np.random.default_rng(0)
    returns = rng.normal(0.0005, 0.01, (300, 3))
    w = _max_sharpe_weights(returns, rf=0.02, n=3)
    assert (w >= -1e-6).all()


def test_max_sharpe_weights_length():
    rng = np.random.default_rng(1)
    n = 5
    returns = rng.normal(0.0005, 0.01, (300, n))
    w = _max_sharpe_weights(returns, rf=0.02, n=n)
    assert len(w) == n
