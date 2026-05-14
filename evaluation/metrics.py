"""Портфолийн гүйцэтгэлийн үзүүлэлтүүд: Sharpe, Drawdown, Calmar, Sortino, VaR."""
import numpy as np
import pandas as pd


def daily_returns(values: pd.Series) -> pd.Series:
    """Portfolio value цувааг өдрийн буцаалт цуваа болгоно."""
    return values.pct_change().dropna()


def annualized_return(values: pd.Series, periods: int = 252) -> float:
    """CAGR (Compound Annual Growth Rate) тооцоолно."""
    total = values.iloc[-1] / values.iloc[0]
    n_years = len(values) / periods
    return float(total ** (1.0 / max(n_years, 1e-8)) - 1.0)


def annualized_volatility(values: pd.Series, periods: int = 252) -> float:
    """Жилийн volatility (өдрийн std × √252) тооцоолно."""
    return float(daily_returns(values).std() * np.sqrt(periods))


def sharpe_ratio(values: pd.Series, rf: float = 0.02, periods: int = 252) -> float:
    """Sharpe ratio = (CAGR − rf) / volatility тооцоолно."""
    ret = daily_returns(values)
    excess = ret - rf / periods
    return float(excess.mean() / (excess.std() + 1e-8) * np.sqrt(periods))


def sortino_ratio(values: pd.Series, rf: float = 0.02, periods: int = 252) -> float:
    """Sortino ratio — доод талын volatility-г л ашиглана. Доошлол байхгүй бол Sharpe×2 буцаана."""
    ret = daily_returns(values)
    excess = ret - rf / periods
    neg = excess[excess < 0]
    if len(neg) == 0:
        return sharpe_ratio(values, rf, periods) * 2.0
    return float(excess.mean() / (neg.std() + 1e-8) * np.sqrt(periods))


def max_drawdown(values: pd.Series) -> float:
    """Maximum peak-to-trough буурлыг тооцоолно (сөрөг тоо)."""
    peak = values.cummax()
    return float(((values - peak) / (peak + 1e-8)).min())


def calmar_ratio(values: pd.Series, periods: int = 252) -> float:
    """Calmar ratio = CAGR / |Max Drawdown| тооцоолно."""
    cagr = annualized_return(values, periods)
    mdd = abs(max_drawdown(values))
    return float(cagr / (mdd + 1e-8))


def var_95(values: pd.Series) -> float:
    """95% Value at Risk (историйн аргаар, өдрийн) тооцоолно."""
    return float(daily_returns(values).quantile(0.05))


def cvar_95(values: pd.Series) -> float:
    """95% CVaR (Expected Shortfall) — сүүлийн 5% дундаж алдагдал."""
    ret = daily_returns(values)
    threshold = ret.quantile(0.05)
    return float(ret[ret <= threshold].mean())


def hit_rate(values: pd.Series) -> float:
    """Эерэг өгөөжтэй өдрийн хувь."""
    ret = daily_returns(values)
    return float((ret > 0).mean())


def information_ratio(
    values: pd.Series,
    benchmark: pd.Series,
    periods: int = 252,
) -> float:
    """Information ratio = Alpha / Tracking Error тооцоолно."""
    strat_ret = daily_returns(values)
    bench_ret = daily_returns(benchmark)
    aligned = strat_ret.align(bench_ret, join="inner")
    excess = aligned[0] - aligned[1]
    tracking_error = excess.std() * np.sqrt(periods) + 1e-8
    alpha = annualized_return(values, periods) - annualized_return(benchmark, periods)
    return float(alpha / tracking_error)


def compute_metrics(
    values: pd.Series,
    benchmark: pd.Series | None = None,
    rf: float = 0.02,
    periods: int = 252,
) -> dict[str, float]:
    """Бүх гүйцэтгэлийн үзүүлэлтийг dict хэлбэрт нэгтгэж буцаана."""
    m: dict[str, float] = {
        "total_return":  float(values.iloc[-1] / values.iloc[0] - 1),
        "cagr":          annualized_return(values, periods),
        "volatility":    annualized_volatility(values, periods),
        "sharpe":        sharpe_ratio(values, rf, periods),
        "sortino":       sortino_ratio(values, rf, periods),
        "max_drawdown":  max_drawdown(values),
        "calmar":        calmar_ratio(values, periods),
        "var_95":        var_95(values),
        "cvar_95":       cvar_95(values),
        "hit_rate":      hit_rate(values),
    }
    if benchmark is not None:
        m["alpha"] = m["cagr"] - annualized_return(benchmark, periods)
        m["info_ratio"] = information_ratio(values, benchmark, periods)
    return m
