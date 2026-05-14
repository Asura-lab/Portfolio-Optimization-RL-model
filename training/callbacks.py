"""MLflow бүртгэл, early stopping, checkpoint хадгалалтын SB3 callback."""
import csv
import logging
from datetime import datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback

from evaluation.metrics import sharpe_ratio

logger = logging.getLogger(__name__)


class PortfolioCallback(BaseCallback):
    """
    Сургалтын явцад validation Sharpe-ийг хянаж, MLflow-д бүртгэдэг callback.

    - eval_freq алхам тутамд validation split дээр үнэлнэ
    - Best model-ийг checkpoint_dir-д хадгална
    - patience алхмын турш сайжрахгүй бол сургалтыг зогсооно
    - log_path өгөгдвөл CSV лог бичнэ (timestamp, step, val_sharpe, val_return, train_mean_reward)
    """

    def __init__(
        self,
        val_env,
        eval_freq: int = 20_000,
        patience: int = 200_000,
        checkpoint_dir: str = "models/checkpoints",
        log_path: str | None = None,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.val_env = val_env
        self.eval_freq = eval_freq
        self.patience = patience
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = Path(log_path) if log_path else None

        self.best_sharpe: float = -np.inf
        self._no_improve_steps: int = 0
        self._ep_rewards: list[float] = []
        self._ep_lengths: list[int] = []
        self._last_eval_timestep: int = -1  # давхардал хааж

        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            # Шинэ файл үүсгэж header бичнэ
            with open(self.log_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "step", "val_sharpe", "val_return", "train_mean_reward"])

    def _on_step(self) -> bool:
        # Эпизод дуусах үед training reward-ийг цуглуулна
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._ep_rewards.append(info["episode"]["r"])
                self._ep_lengths.append(info["episode"]["l"])

        if self.n_calls % self.eval_freq == 0:
            self._run_evaluation()

        if self._no_improve_steps >= self.patience:
            if self.verbose:
                logger.info(f"Early stopping: {self.patience} алхмын туршид сайжрахгүй байна")
            return False

        return True

    def _run_evaluation(self) -> None:
        """Validation орчин дээр нэг бүтэн эпизод ажиллуулж Sharpe тооцоолно."""
        if self.num_timesteps == self._last_eval_timestep:
            return
        self._last_eval_timestep = self.num_timesteps

        obs, _ = self.val_env.reset()
        portfolio_values = [self.val_env.initial_capital]
        terminated = truncated = False

        while not (terminated or truncated):
            action, _ = self.model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = self.val_env.step(action)
            portfolio_values.append(info["portfolio_value"])

        values = pd.Series(portfolio_values)
        val_sharpe = sharpe_ratio(values)
        val_return = float(values.iloc[-1] / values.iloc[0] - 1)

        # MLflow бүртгэл
        train_mean_reward = float(np.mean(self._ep_rewards[-100:])) if self._ep_rewards else float("nan")
        metrics = {"val_sharpe": val_sharpe, "val_return": val_return}
        if self._ep_rewards:
            metrics["train_mean_reward"] = train_mean_reward
            metrics["train_mean_ep_len"] = float(np.mean(self._ep_lengths[-100:]))
        mlflow.log_metrics(metrics, step=self.num_timesteps)

        # CSV лог хадгалах (append mode — crash resilient)
        if self.log_path:
            with open(self.log_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    self.num_timesteps,
                    round(val_sharpe, 6),
                    round(val_return, 6),
                    round(train_mean_reward, 6),
                ])

        if val_sharpe > self.best_sharpe:
            self.best_sharpe = val_sharpe
            self._no_improve_steps = 0
            self.model.save(str(self.checkpoint_dir / "best_model"))
            if self.verbose:
                logger.info(
                    f"  Step {self.num_timesteps:>8,} | Val Sharpe: {val_sharpe:.3f} ✓ (best)"
                )
        else:
            self._no_improve_steps += self.eval_freq
            if self.verbose:
                logger.info(
                    f"  Step {self.num_timesteps:>8,} | Val Sharpe: {val_sharpe:.3f} "
                    f"(best: {self.best_sharpe:.3f}, no-improve: {self._no_improve_steps:,})"
                )
