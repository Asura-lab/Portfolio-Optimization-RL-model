"""Гүйцэтгэлийн үзүүлэлтүүдийн unit тестүүд."""
import numpy as np
import pandas as pd
import pytest

from evaluation.metrics import (
    annualized_return,
    annualized_volatility,
    calmar_ratio,
    compute_metrics,
    cvar_95,
    daily_returns,
    hit_rate,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
    var_95,
)


def flat_portfolio(n: int = 300, daily_ret: float = 0.0005) -> pd.Series:
    """Тогтмол өдрийн өгөөжтэй portfolio value цуваа."""
    return pd.Series(1000.0 * np.cumprod(np.ones(n) * (1 + daily_ret)))


def random_portfolio(n: int = 500, seed: int = 42) -> pd.Series:
    """Санамсаргүй portfolio value цуваа."""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0005, 0.01, n)
    return pd.Series(1000.0 * np.cumprod(1 + ret))


# ── daily_returns ────────────────────────────────────────────────────────────────

def test_daily_returns_length():
    v = flat_portfolio(100)
    assert len(daily_returns(v)) == 99


def test_daily_returns_flat_portfolio():
    v = flat_portfolio(100, daily_ret=0.001)
    ret = daily_returns(v)
    assert (ret.round(6) == 0.001).all()


# ── annualized_return ────────────────────────────────────────────────────────────

def test_annualized_return_positive_trend():
    v = flat_portfolio(252, daily_ret=0.001)
    cagr = annualized_return(v)
    assert cagr > 0


def test_annualized_return_one_year():
    """252 өдрийн 0.1% өдрийн өгөөж → жилийн CAGR ≈ 28%."""
    v = flat_portfolio(252, daily_ret=0.001)
    cagr = annualized_return(v)
    assert 0.20 < cagr < 0.40


# ── sharpe_ratio ─────────────────────────────────────────────────────────────────

def test_sharpe_positive_for_uptrend():
    v = flat_portfolio(252, daily_ret=0.001)
    assert sharpe_ratio(v) > 0


def test_sharpe_flat_is_low():
    """Тэгш өгөөжтэй портфолийн Sharpe бага байна."""
    rng = np.random.default_rng(0)
    ret = rng.normal(0, 0.001, 300)
    v = pd.Series(1000 * np.cumprod(1 + ret))
    assert abs(sharpe_ratio(v)) < 2.0


def test_sharpe_higher_for_better_return():
    v_good = flat_portfolio(252, daily_ret=0.002)
    v_bad = flat_portfolio(252, daily_ret=0.0005)
    assert sharpe_ratio(v_good) > sharpe_ratio(v_bad)


# ── max_drawdown ─────────────────────────────────────────────────────────────────

def test_max_drawdown_no_decline_is_zero():
    v = flat_portfolio(100, daily_ret=0.001)
    assert max_drawdown(v) >= -1e-6  # ~0


def test_max_drawdown_known_crash():
    """50% буурал → max drawdown ≈ -0.5."""
    v = pd.Series([100.0, 80.0, 60.0, 50.0, 70.0, 90.0])
    dd = max_drawdown(v)
    assert dd < -0.45


def test_max_drawdown_negative():
    v = random_portfolio()
    assert max_drawdown(v) <= 0


# ── calmar_ratio ─────────────────────────────────────────────────────────────────

def test_calmar_positive_for_uptrend():
    v = flat_portfolio(252, daily_ret=0.001)
    # Flat portfolio has ~0 drawdown, calmar could be very high
    assert calmar_ratio(v) >= 0


def test_calmar_finite():
    v = random_portfolio()
    assert np.isfinite(calmar_ratio(v))


# ── sortino_ratio ────────────────────────────────────────────────────────────────

def test_sortino_finite():
    v = random_portfolio()
    assert np.isfinite(sortino_ratio(v))


def test_sortino_no_downside_returns_positive():
    """Доошлол байхгүй портфолийн Sortino эерэг, finite байна."""
    v = flat_portfolio(252, daily_ret=0.001)
    s = sortino_ratio(v)
    assert np.isfinite(s) and s > 0


# ── VaR / CVaR ───────────────────────────────────────────────────────────────────

def test_var_95_negative():
    v = random_portfolio()
    assert var_95(v) < 0


def test_cvar_lte_var():
    """CVaR нь VaR-аас бага буюу тэнцүү байна (tail average ≤ quantile)."""
    v = random_portfolio()
    assert cvar_95(v) <= var_95(v) + 1e-8


# ── hit_rate ─────────────────────────────────────────────────────────────────────

def test_hit_rate_between_zero_and_one():
    v = random_portfolio()
    assert 0 <= hit_rate(v) <= 1


def test_hit_rate_all_positive():
    v = flat_portfolio(100, daily_ret=0.001)
    assert hit_rate(v) == 1.0


# ── compute_metrics ───────────────────────────────────────────────────────────────

def test_compute_metrics_returns_dict():
    v = random_portfolio()
    m = compute_metrics(v)
    assert isinstance(m, dict)


def test_compute_metrics_expected_keys():
    v = random_portfolio()
    m = compute_metrics(v)
    for key in ["total_return", "cagr", "sharpe", "max_drawdown", "calmar"]:
        assert key in m, f"'{key}' гүйцэтгэлийн dict-д байхгүй"


def test_compute_metrics_with_benchmark_adds_alpha():
    v = random_portfolio(seed=1)
    bench = random_portfolio(seed=2)
    m = compute_metrics(v, benchmark=bench)
    assert "alpha" in m
    assert "info_ratio" in m


def test_compute_metrics_all_finite():
    v = random_portfolio()
    m = compute_metrics(v)
    for k, val in m.items():
        assert np.isfinite(val), f"{k} = {val} (finite биш)"
