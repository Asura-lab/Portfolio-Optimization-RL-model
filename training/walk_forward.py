"""Walk-forward validation: 3 цонхоор PPO сургаж үнэлнэ."""
import logging
import sys
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.portfolio_env import PortfolioEnv
from evaluation.backtest import compare_all
from evaluation.metrics import compute_metrics
from evaluation.plots import (
    plot_training_log,
    plot_wf_summary,
    save_backtest_report,
)
from models.agent import PortfolioExtractor
from training.callbacks import PortfolioCallback

logger = logging.getLogger(__name__)

# ── Walk-forward цонхнууд ─────────────────────────────────────────────────────────
WF_WINDOWS = [
    {
        "name": "WF1",
        "train_start": "2010-01-01", "train_end": "2016-12-31",
        "val_start":   "2017-01-01", "val_end":   "2018-12-31",
    },
    {
        "name": "WF2",
        "train_start": "2010-01-01", "train_end": "2018-12-31",
        "val_start":   "2019-01-01", "val_end":   "2020-12-31",
    },
    {
        "name": "WF3",
        "train_start": "2010-01-01", "train_end": "2020-12-31",
        "val_start":   "2021-01-01", "val_end":   "2022-12-31",
    },
]


def _load_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def prepare_wf_splits(
    windows: list[dict],
    tickers: list[str],
    engineered_dir: str = "data/engineered",
    splits_dir: str = "data/splits",
) -> None:
    """Engineered parquet файлуудыг огноогоор хайчилж WF split-д хадгална."""
    eng_path = Path(engineered_dir)
    splits_path = Path(splits_dir)

    for w in windows:
        name = w["name"]
        logger.info(f"[{name}] splits бэлдэж байна...")

        for split_type, s_date, e_date in [
            ("train", w["train_start"], w["train_end"]),
            ("val",   w["val_start"],   w["val_end"]),
        ]:
            out_dir = splits_path / f"{name.lower()}_{split_type}"
            out_dir.mkdir(parents=True, exist_ok=True)

            for ticker in tickers:
                src = eng_path / f"{ticker}.parquet"
                if not src.exists():
                    logger.warning(f"  {ticker}.parquet олдсонгүй, алгасав")
                    continue
                df = pd.read_parquet(src)
                if "Date" in df.columns:
                    df = df.set_index("Date")
                df.index = pd.to_datetime(df.index)
                sliced = df.loc[s_date:e_date]
                if len(sliced) < 30:
                    logger.warning(f"  {ticker} [{split_type}]: {len(sliced)} мөр — хэтэрхий бага")
                sliced.to_parquet(out_dir / f"{ticker}.parquet")

            logger.info(f"  [{name}/{split_type}] {len(tickers)} ticker → {out_dir}")


def _ep_length_from_split(split_path: str, ticker: str, lookback: int) -> int:
    """Тухайн split дотор хэдэн алхам тоглох эпизодын урт тооцоолно."""
    df = pd.read_parquet(Path(split_path) / f"{ticker}.parquet")
    return max(len(df) - lookback - 1, 1)


def train_fold(
    window: dict,
    env_cfg: dict,
    train_cfg: dict,
    results_dir: str = "results/walk_forward",
) -> dict:
    """
    Нэг walk-forward цонхонд PPO сургана.

    Returns:
        dict with val_sharpe, val_return, model_path
    """
    name = window["name"]
    fold_dir = Path(results_dir) / name
    fold_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = Path("models/walk_forward") / name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    log_path = fold_dir / "training_log.csv"
    ppo_cfg = train_cfg["ppo"]
    tr_cfg = train_cfg["training"]

    tickers = env_cfg["tickers"]
    n_assets = len(tickers)
    splits_dir = env_cfg.get("splits_dir", "data/splits")
    train_split = f"{name.lower()}_train"
    val_split   = f"{name.lower()}_val"

    # Splits_dir-ийг WF split-д зааж өгнө
    env_cfg_fold = {**env_cfg, "splits_dir": splits_dir}

    # Episode length
    train_ep_len = _ep_length_from_split(
        Path(splits_dir) / train_split, tickers[0], env_cfg["lookback"]
    )
    val_ep_len = _ep_length_from_split(
        Path(splits_dir) / val_split, tickers[0], env_cfg["lookback"]
    )

    logger.info(f"[{name}] train_ep_len={train_ep_len}, val_ep_len={val_ep_len}")

    def _make_train_env():
        env = PortfolioEnv(
            tickers=tickers,
            split=train_split,
            lookback=env_cfg["lookback"],
            episode_length=train_ep_len,
            transaction_cost=env_cfg["transaction_cost"],
            slippage=env_cfg["slippage"],
            alpha=env_cfg["alpha"],
            beta=env_cfg["beta"],
            gamma=env_cfg["gamma"],
            simple_features=env_cfg["simple_features"],
            random_start=True,
            splits_dir=splits_dir,
        )
        return Monitor(env)

    vec_env = DummyVecEnv([_make_train_env] * tr_cfg["n_envs"])
    vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True, gamma=ppo_cfg["gamma"])

    val_env = PortfolioEnv(
        tickers=tickers,
        split=val_split,
        lookback=env_cfg["lookback"],
        episode_length=val_ep_len,
        simple_features=env_cfg["simple_features"],
        random_start=False,
        splits_dir=splits_dir,
    )

    n_features = len(val_env._feature_cols)

    policy_kwargs = dict(
        features_extractor_class=PortfolioExtractor,
        features_extractor_kwargs=dict(
            n_assets=n_assets,
            lookback=env_cfg["lookback"],
            n_features=n_features,
            features_dim=tr_cfg["features_dim"],
        ),
        net_arch=dict(pi=[128, 64], vf=[128, 64]),
    )

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=ppo_cfg["learning_rate"],
        n_steps=ppo_cfg["n_steps"],
        batch_size=ppo_cfg["batch_size"],
        n_epochs=ppo_cfg["n_epochs"],
        gamma=ppo_cfg["gamma"],
        gae_lambda=ppo_cfg["gae_lambda"],
        clip_range=ppo_cfg["clip_range"],
        ent_coef=ppo_cfg["ent_coef"],
        vf_coef=ppo_cfg["vf_coef"],
        max_grad_norm=ppo_cfg["max_grad_norm"],
        policy_kwargs=policy_kwargs,
        verbose=0,
        seed=tr_cfg["seed"],
        device="cpu",
    )

    logger.info(f"[{name}] PPO {sum(p.numel() for p in model.policy.parameters()):,} параметр | {ppo_cfg['total_timesteps']:,} алхам")

    callback = PortfolioCallback(
        val_env=val_env,
        eval_freq=tr_cfg["eval_freq"],
        patience=tr_cfg["early_stopping_patience"],
        checkpoint_dir=str(checkpoint_dir),
        log_path=str(log_path),
        verbose=1,
    )

    with mlflow.start_run(run_name=f"PPO_{name}", nested=True):
        mlflow.log_params({
            **ppo_cfg,
            "fold": name,
            "n_assets": n_assets,
            "n_features": n_features,
            "train_ep_len": train_ep_len,
            "val_ep_len": val_ep_len,
        })

        model.learn(
            total_timesteps=ppo_cfg["total_timesteps"],
            callback=callback,
            log_interval=tr_cfg["log_interval"],
            progress_bar=True,
            reset_num_timesteps=True,
        )

        model.save(str(checkpoint_dir / "final_model"))
        vec_env.save(str(checkpoint_dir / "vec_normalize.pkl"))
        mlflow.log_metric("best_val_sharpe", callback.best_sharpe)

    logger.info(f"[{name}] Best Val Sharpe: {callback.best_sharpe:.3f} | лог: {log_path}")

    # Training log график
    plot_training_log(str(log_path), str(fold_dir), fold_name=name)

    val_env.close()
    vec_env.close()

    return {
        "fold": name,
        "val_sharpe": callback.best_sharpe,
        "model_path": str(checkpoint_dir / "best_model"),
        "vec_normalize_path": str(checkpoint_dir / "vec_normalize.pkl"),
    }


def run_walk_forward(
    env_mode: str = "full_10",
    env_cfg_path: str = "configs/env_config.yaml",
    train_cfg_path: str = "configs/train_config.yaml",
    results_dir: str = "results/walk_forward",
) -> None:
    """
    Walk-forward validation бүрэн явуулна.

    1. WF splits бэлдэнэ
    2. WF1, WF2, WF3 фолдуудад тус тус сургана
    3. WF3 загварыг стандарт test split (2021-2024) дээр үнэлнэ
    4. Бүх графикийг хадгална
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )

    env_cfg = _load_yaml(env_cfg_path)[env_mode]
    train_cfg = _load_yaml(train_cfg_path)
    tickers = env_cfg["tickers"]
    splits_dir = env_cfg.get("splits_dir", "data/splits")

    Path(results_dir).mkdir(parents=True, exist_ok=True)

    # ── 1. WF splits бэлдэх ──────────────────────────────────────────────────────
    logger.info("=== Walk-forward splits бэлдэж байна ===")
    prepare_wf_splits(
        WF_WINDOWS, tickers,
        engineered_dir="data/engineered",
        splits_dir=splits_dir,
    )

    # ── 2. Фолд бүрд сургах ──────────────────────────────────────────────────────
    fold_results = []
    with mlflow.start_run(run_name=f"WalkForward_{env_mode}"):
        for window in WF_WINDOWS:
            logger.info(f"\n{'='*50}")
            logger.info(f"=== {window['name']} сургаж байна ===")
            logger.info(f"  Train: {window['train_start']} – {window['train_end']}")
            logger.info(f"  Val:   {window['val_start']} – {window['val_end']}")
            logger.info(f"{'='*50}")
            result = train_fold(window, env_cfg, train_cfg, results_dir)
            fold_results.append(result)

        # ── 3. Walk-forward summary ───────────────────────────────────────────────
        wf_summary = pd.DataFrame(fold_results).set_index("fold")
        wf_summary.to_csv(Path(results_dir) / "wf_summary.csv")
        logger.info(f"\nWalk-forward дүн:\n{wf_summary[['val_sharpe']].to_string()}")
        plot_wf_summary(wf_summary, results_dir)

        # ── 4. WF3 загварыг test split дээр үнэлэх ───────────────────────────────
        logger.info("\n=== WF3 загварыг test split (2021-2024) дээр үнэлж байна ===")
        wf3_result = next(r for r in fold_results if r["fold"] == "WF3")

        best_model = PPO.load(wf3_result["model_path"], device="cpu")

        metrics_df, equity_dict, weights_df = compare_all(
            model=best_model,
            tickers=tickers,
            split="test",
            lookback=env_cfg["lookback"],
            simple_features=env_cfg["simple_features"],
            splits_dir=splits_dir,
        )

        # MLflow лог
        rl_metrics = metrics_df.loc["RL Agent"].to_dict() if "RL Agent" in metrics_df.index else {}
        for k, v in rl_metrics.items():
            try:
                mlflow.log_metric(f"test_{k}", float(v))
            except Exception:
                pass

        # Бүх график хадгалах
        test_out = str(Path(results_dir) / "WF3_test")
        save_backtest_report(equity_dict, weights_df, metrics_df, out_dir=test_out)

        logger.info(f"\n=== Дүгнэлт ===")
        logger.info(f"\n{metrics_df.to_string()}")
        logger.info(f"\nБүх үр дүн хадгаллаа → {results_dir}/")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="full_10", choices=["simple", "full_10", "full"])
    parser.add_argument("--results-dir", default="results/walk_forward")
    args = parser.parse_args()

    run_walk_forward(env_mode=args.mode, results_dir=args.results_dir)
