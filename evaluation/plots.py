"""Backtesting үр дүнг Plotly (HTML) болон Matplotlib (PNG) хэлбэрт хадгалах."""
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)

COLORS = {
    "RL Agent":     "#2563EB",
    "Buy & Hold":   "#16A34A",
    "Equal Weight": "#D97706",
    "Markowitz":    "#DC2626",
}
DEFAULT_COLOR = "#6B7280"


# ── Дотоод туслах ────────────────────────────────────────────────────────────────

def _color(name: str) -> str:
    return COLORS.get(name, DEFAULT_COLOR)


def _drawdown_series(values: pd.Series) -> pd.Series:
    peak = values.cummax()
    return (values - peak) / (peak + 1e-8) * 100


def _rolling_sharpe(values: pd.Series, window: int = 60) -> pd.Series:
    ret = values.pct_change().dropna()
    return ret.rolling(window).mean() / (ret.rolling(window).std() + 1e-8) * np.sqrt(252)


def _save_fig(fig: go.Figure, path: Path, title: str) -> None:
    """Plotly figure-ийг HTML болон PNG хэлбэрт хадгална."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path.with_suffix(".html")))
    try:
        fig.write_image(str(path.with_suffix(".png")), width=1400, height=700, scale=2)
        logger.info(f"Хадгаллаа: {path.with_suffix('.png')}")
    except Exception as e:
        logger.warning(f"PNG хадгалах боломжгүй (kaleido шаардлагатай): {e}")
    logger.info(f"Хадгаллаа: {path.with_suffix('.html')}")


# ── Equity Curve ─────────────────────────────────────────────────────────────────

def plot_equity_curves(
    equity: dict[str, pd.Series],
    out_dir: str,
    title: str = "Equity Curves — Test Split (2021–2024)",
) -> None:
    """Бүх стратегийн equity curve-ийг нэг графикт харуулна."""
    fig = go.Figure()
    for name, values in equity.items():
        norm = values / values.iloc[0] * 100
        fig.add_trace(go.Scatter(
            x=norm.index, y=norm.values,
            name=name, mode="lines",
            line=dict(color=_color(name), width=2.5 if name == "RL Agent" else 1.5),
        ))
    fig.add_hline(y=100, line_dash="dot", line_color="gray", opacity=0.5)
    fig.update_layout(
        title=title, yaxis_title="Normalized Value (Base=100)",
        xaxis_title="Date", legend=dict(x=0.01, y=0.99),
        template="plotly_white", height=600,
    )
    _save_fig(fig, Path(out_dir) / "equity_curves", title)
    _plot_equity_curves_mpl(equity, out_dir, title)


def _plot_equity_curves_mpl(equity: dict, out_dir: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(14, 6))
    for name, values in equity.items():
        norm = values / values.iloc[0] * 100
        lw = 2.5 if name == "RL Agent" else 1.5
        ax.plot(norm.index, norm.values, label=name, color=_color(name), linewidth=lw)
    ax.axhline(100, linestyle="--", color="gray", alpha=0.5)
    ax.set_title(title, fontsize=14)
    ax.set_ylabel("Normalized Value (Base=100)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = Path(out_dir) / "equity_curves_mpl.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"Хадгаллаа: {path}")


# ── Drawdown ─────────────────────────────────────────────────────────────────────

def plot_drawdown(
    equity: dict[str, pd.Series],
    out_dir: str,
    title: str = "Drawdown — Test Split",
) -> None:
    """Бүх стратегийн drawdown-ийг харуулна."""
    fig = go.Figure()
    for name, values in equity.items():
        dd = _drawdown_series(values)
        fig.add_trace(go.Scatter(
            x=dd.index, y=dd.values, name=name, mode="lines",
            fill="tozeroy" if name == "RL Agent" else None,
            line=dict(color=_color(name), width=2 if name == "RL Agent" else 1.2),
            opacity=0.8,
        ))
    fig.update_layout(
        title=title, yaxis_title="Drawdown (%)",
        template="plotly_white", height=500,
    )
    _save_fig(fig, Path(out_dir) / "drawdown", title)


# ── Rolling Sharpe ───────────────────────────────────────────────────────────────

def plot_rolling_sharpe(
    equity: dict[str, pd.Series],
    out_dir: str,
    window: int = 60,
    title: str = "Rolling 60-Day Sharpe Ratio",
) -> None:
    """60 өдрийн гулсах Sharpe ratio-г харуулна."""
    fig = go.Figure()
    for name, values in equity.items():
        rs = _rolling_sharpe(values, window)
        fig.add_trace(go.Scatter(
            x=rs.index, y=rs.values, name=name, mode="lines",
            line=dict(color=_color(name), width=2 if name == "RL Agent" else 1.2),
        ))
    fig.add_hline(y=1.0, line_dash="dash", line_color="black",
                  annotation_text="Target (1.0)", opacity=0.6)
    fig.add_hline(y=0, line_dash="dot", line_color="gray", opacity=0.4)
    fig.update_layout(
        title=title, yaxis_title="Sharpe Ratio (annualized)",
        template="plotly_white", height=500,
    )
    _save_fig(fig, Path(out_dir) / "rolling_sharpe", title)


# ── Weights Heatmap ───────────────────────────────────────────────────────────────

def plot_weights(
    weights_df: pd.DataFrame,
    out_dir: str,
    title: str = "RL Agent — Portfolio Weights Over Time",
) -> None:
    """RL агентийн жингийн хувьслыг stacked area chart хэлбэрт харуулна."""
    fig = go.Figure()
    palette = plt.cm.tab10.colors
    cols = weights_df.columns.tolist()

    for i, col in enumerate(cols):
        color = f"rgba({int(palette[i%10][0]*255)},{int(palette[i%10][1]*255)},{int(palette[i%10][2]*255)},0.75)"
        fig.add_trace(go.Scatter(
            x=weights_df.index, y=(weights_df[col] * 100).values,
            name=col, stackgroup="one", mode="none",
            fillcolor=color,
        ))
    fig.update_layout(
        title=title,
        yaxis=dict(title="Weight (%)", range=[0, 100]),
        template="plotly_white", height=500,
    )
    _save_fig(fig, Path(out_dir) / "weights_allocation", title)


# ── Walk-forward summary ──────────────────────────────────────────────────────────

def plot_wf_summary(
    wf_summary: pd.DataFrame,
    out_dir: str,
    title: str = "Walk-Forward Validation Sharpe Ratio",
) -> None:
    """Walk-forward фолд бүрийн val/test Sharpe-ийг харуулна."""
    fig = go.Figure()
    if "val_sharpe" in wf_summary.columns:
        fig.add_trace(go.Bar(
            x=wf_summary.index, y=wf_summary["val_sharpe"],
            name="Val Sharpe", marker_color="#2563EB",
        ))
    if "test_sharpe" in wf_summary.columns:
        fig.add_trace(go.Bar(
            x=wf_summary.index, y=wf_summary["test_sharpe"],
            name="Test Sharpe", marker_color="#16A34A",
        ))
    fig.add_hline(y=1.0, line_dash="dash", line_color="red",
                  annotation_text="Target", opacity=0.7)
    fig.update_layout(
        title=title, yaxis_title="Sharpe Ratio",
        barmode="group", template="plotly_white", height=450,
    )
    _save_fig(fig, Path(out_dir) / "wf_summary", title)


# ── Training log ─────────────────────────────────────────────────────────────────

def plot_training_log(
    log_path: str,
    out_dir: str,
    fold_name: str = "",
) -> None:
    """Сургалтын явцын CSV-г уншаад val Sharpe-ийн хувьслыг харуулна."""
    df = pd.read_csv(log_path)
    if "step" not in df.columns or "val_sharpe" not in df.columns:
        return

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["step"], y=df["val_sharpe"],
        mode="lines+markers", name="Val Sharpe",
        line=dict(color="#2563EB", width=2),
    ))
    fig.add_hline(y=df["val_sharpe"].max(), line_dash="dot",
                  line_color="green", annotation_text=f"Best: {df['val_sharpe'].max():.3f}")
    fig.add_hline(y=1.0, line_dash="dash", line_color="red", opacity=0.5)
    fig.update_layout(
        title=f"Training Progress — Val Sharpe {fold_name}",
        xaxis_title="Training Steps", yaxis_title="Sharpe Ratio",
        template="plotly_white", height=450,
    )
    name = f"training_log_{fold_name}" if fold_name else "training_log"
    _save_fig(fig, Path(out_dir) / name, "")


# ── All-in-one ───────────────────────────────────────────────────────────────────

def save_backtest_report(
    equity: dict[str, pd.Series],
    weights_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    out_dir: str = "results/backtest",
) -> None:
    """Бүх график болон CSV тайланг нэг дуудалтаар хадгална."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    plot_equity_curves(equity, out_dir)
    plot_drawdown(equity, out_dir)
    plot_rolling_sharpe(equity, out_dir)
    plot_weights(weights_df, out_dir)

    # CSV хадгалах
    metrics_csv = Path(out_dir) / "metrics_comparison.csv"
    metrics_df.to_csv(metrics_csv)
    logger.info(f"Хадгаллаа: {metrics_csv}")

    weights_csv = Path(out_dir) / "weights_history.csv"
    weights_df.to_csv(weights_csv)
    logger.info(f"Хадгаллаа: {weights_csv}")

    logger.info(f"Бүх тайлан хадгаллаа → {out_dir}/")
