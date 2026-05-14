"""Портфолио арилжааны Gymnasium орчин."""
import logging
from collections import deque
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

logger = logging.getLogger(__name__)

# Хялбаршуулсан орчны feature-үүд (6 баганa)
SIMPLE_FEATURES = ["return_5d", "return_20d", "vol_5d", "vol_20d", "rsi_14", "macd"]


class PortfolioEnv(gym.Env):
    """
    N хөрөнгө + мөнгөн хөрөнгийн портфолио арилжааны орчин.

    Observation:
        [market_features (lookback×N×F, flatten), weights (N+1), cum_return, drawdown]
    Action:
        N+1 float [0, 1] → softmax нормализаци → портфолийн жин
    Reward:
        alpha * log_return - beta * transaction_cost - gamma * drawdown
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        tickers: list[str],
        split: str = "train",
        lookback: int = 20,
        episode_length: int = 252,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        alpha: float = 1.0,
        beta: float = 0.5,
        gamma: float = 0.3,
        initial_capital: float = 1_000_000.0,
        simple_features: bool = True,
        random_start: bool = True,
        splits_dir: str = "data/splits",
        processed_dir: str = "data/processed",
        render_mode: Optional[str] = None,
        sharpe_window: int = 20,
    ) -> None:
        super().__init__()

        self.tickers = list(tickers)
        self.n_assets = len(tickers)
        self.split = split
        self.lookback = lookback
        self.episode_length = episode_length
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.initial_capital = float(initial_capital)
        self.simple_features = simple_features
        self.random_start = random_start
        self.render_mode = render_mode
        self.sharpe_window = sharpe_window

        self._load_data(splits_dir, processed_dir)
        self._setup_spaces()

        # Episode state — reset()-д эхлүүлнэ
        self._step_count: int = 0
        self._current_idx: int = lookback
        self._portfolio_value: float = initial_capital
        self._peak_value: float = initial_capital
        self._weights: np.ndarray = self._cash_weights()
        self._ret_buffer: deque = deque(maxlen=sharpe_window)

    # ── Өгөгдөл ачаалах ─────────────────────────────────────────────────────────

    def _load_data(self, splits_dir: str, processed_dir: str) -> None:
        """Feature болон үнийн өгөгдлийг ачаалж нийтлэг огноогоор align хийнэ."""
        split_path = Path(splits_dir) / self.split
        feature_dfs: dict[str, pd.DataFrame] = {}

        for ticker in self.tickers:
            path = split_path / f"{ticker}.parquet"
            if not path.exists():
                raise FileNotFoundError(f"Feature өгөгдөл олдсонгүй: {path}")
            feature_dfs[ticker] = pd.read_parquet(path)

        # Нийтлэг огноо
        common_idx = feature_dfs[self.tickers[0]].index
        for df in feature_dfs.values():
            common_idx = common_idx.intersection(df.index)
        common_idx = common_idx.sort_values()

        # Feature баганаа сонгох
        all_cols = feature_dfs[self.tickers[0]].columns.tolist()
        self._feature_cols: list[str] = (
            [c for c in SIMPLE_FEATURES if c in all_cols]
            if self.simple_features
            else all_cols
        )

        # [T, N, F] tensor
        stacked = np.stack(
            [feature_dfs[t].loc[common_idx, self._feature_cols].values for t in self.tickers],
            axis=1,
        ).astype(np.float32)
        self._features: np.ndarray = np.nan_to_num(stacked, nan=0.0, posinf=3.0, neginf=-3.0)
        self._dates = common_idx

        # Өдрийн буцаалт [T, N] — портфолийн утга тооцооллын тулд
        prices = pd.DataFrame(
            {t: pd.read_parquet(Path(processed_dir) / f"{t}.parquet")["Close"] for t in self.tickers}
        ).reindex(common_idx)
        self._day_returns: np.ndarray = prices.pct_change().fillna(0.0).values.astype(np.float32)

        min_len = self.lookback + self.episode_length + 1
        if len(common_idx) < min_len:
            raise ValueError(f"Өгөгдөл хэтэрхий бага: {len(common_idx)} < {min_len}")

        logger.info(
            f"[{self.split}] {len(common_idx)} өдөр | "
            f"{self.n_assets} хөрөнгө | {len(self._feature_cols)} feature"
        )

    def _setup_spaces(self) -> None:
        """Observation болон action space-ийг тодорхойлно."""
        market_dim = self.lookback * self.n_assets * len(self._feature_cols)
        obs_dim = market_dim + (self.n_assets + 1) + 2  # weights + cum_return + drawdown

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        # SB3 зөвлөмж: symmetric [-1, 1] — softmax нормализаци хийгдэх тул range хамаагүй
        self.action_space = spaces.Box(
            low=np.float32(-1.0),
            high=np.float32(1.0),
            shape=(self.n_assets + 1,),
            dtype=np.float32,
        )

    # ── Gym гол функцүүд ─────────────────────────────────────────────────────────

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[np.ndarray, dict]:
        """Орчинг анхны байдалд оруулж эхний observation буцаана."""
        super().reset(seed=seed)

        max_start = len(self._dates) - self.episode_length - 1
        if self.random_start and max_start > self.lookback:
            self._current_idx = int(self.np_random.integers(self.lookback, max_start))
        else:
            self._current_idx = self.lookback

        self._step_count = 0
        self._portfolio_value = self.initial_capital
        self._peak_value = self.initial_capital
        self._weights = self._cash_weights()
        self._ret_buffer.clear()

        return self._get_obs(), self._info()

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Нэг арилжааны алхам:
          1. Softmax → шинэ жин
          2. Гүйлгээний зардал тооцоолох
          3. Зах зээл нэг өдөр урагш явах
          4. Портфолийн шинэ утга тооцоолох
          5. Шагнал тооцоолох
          6. Жин drift хийх
        """
        new_w = _softmax(action)

        # Гүйлгээний зардал (зөвхөн хөрөнгийн turnover, мөнгөн хөрөнгийн биш)
        turnover = float(np.abs(new_w[:-1] - self._weights[:-1]).sum())
        tc = turnover * (self.transaction_cost + self.slippage)

        # Зах зээлийн өгөөж
        day_ret = self._day_returns[self._current_idx]       # [N]
        ret_ext = np.append(day_ret, 0.0).astype(np.float32) # cash → 0

        portfolio_ret = float(np.dot(new_w, ret_ext))
        log_ret = float(np.log1p(max(portfolio_ret, -0.9999)))

        # Портфолийн шинэ утга (гүйлгээний зардал тооцоотой)
        self._portfolio_value *= (1.0 + portfolio_ret) * (1.0 - tc)
        self._peak_value = max(self._peak_value, self._portfolio_value)
        drawdown = float(
            (self._peak_value - self._portfolio_value) / (self._peak_value + 1e-8)
        )

        # Rolling Sharpe reward — буфер дүүрсний дараа log_ret-ийн оронд ашиглана
        self._ret_buffer.append(log_ret)
        if len(self._ret_buffer) >= 10:
            rets = np.asarray(self._ret_buffer)
            sharpe_approx = float(rets.mean() / (rets.std() + 1e-8) * np.sqrt(252))
            base = sharpe_approx
        else:
            base = log_ret * 252  # Жилийн хэмжүүрт оруулах (Sharpe-тай ойролцоо масштаб)

        reward = float(self.alpha * base - self.beta * tc - self.gamma * drawdown)

        # Зах зээлийн хөдөлгөөний дараа жин drift хийнэ
        drifted = new_w * (1.0 + ret_ext)
        self._weights = (drifted / (drifted.sum() + 1e-8)).astype(np.float32)

        self._current_idx += 1
        self._step_count += 1

        terminated = (
            self._step_count >= self.episode_length
            or self._portfolio_value < self.initial_capital * 0.1
        )
        info = self._info(portfolio_ret=portfolio_ret, drawdown=drawdown, tc=tc)
        return self._get_obs(), reward, terminated, False, info

    def render(self) -> None:
        """Портфолийн одоогийн байдлыг хэвлэнэ."""
        if self.render_mode != "human":
            return
        labels = self.tickers + ["CASH"]
        top3 = sorted(zip(labels, self._weights.tolist()), key=lambda x: -x[1])[:3]
        print(
            f"Step {self._step_count:>4d} | "
            f"${self._portfolio_value:>14,.0f} | "
            f"{(self._portfolio_value / self.initial_capital - 1)*100:>+6.1f}% | "
            f"Top: {dict(top3)}"
        )

    # ── Дотоод туслах функцүүд ───────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        """Market feature + портфолийн байдлыг нэг float32 вектор болгоно."""
        market = self._features[self._current_idx - self.lookback : self._current_idx]
        cum_ret = float(self._portfolio_value / self.initial_capital - 1.0)
        dd = float((self._peak_value - self._portfolio_value) / (self._peak_value + 1e-8))
        return np.concatenate(
            [market.flatten(), self._weights, np.float32([cum_ret, dd])]
        ).astype(np.float32)

    def _info(
        self,
        portfolio_ret: float = 0.0,
        drawdown: float = 0.0,
        tc: float = 0.0,
    ) -> dict:
        """Info dict."""
        return {
            "portfolio_value": self._portfolio_value,
            "portfolio_return": portfolio_ret,
            "drawdown": drawdown,
            "transaction_cost": tc,
            "weights": self._weights.copy(),
            "step": self._step_count,
        }

    def _cash_weights(self) -> np.ndarray:
        """Бүх мөнгөн хөрөнгөд байрлуулсан анхны жин."""
        w = np.zeros(self.n_assets + 1, dtype=np.float32)
        w[-1] = 1.0
        return w


# ── Module-level helper ──────────────────────────────────────────────────────────

def _softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    x = np.asarray(x, dtype=np.float64)
    x -= x.max()
    e = np.exp(x)
    return (e / e.sum()).astype(np.float32)
