"""PPO агент сургах үндсэн скрипт."""
import logging
import sys
from pathlib import Path

import mlflow
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.portfolio_env import PortfolioEnv
from models.agent import PortfolioExtractor
from training.callbacks import PortfolioCallback

logger = logging.getLogger(__name__)


def _load_yaml(path: str) -> dict:
    """YAML тохиргооны файл уншина."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _split_episode_length(env_cfg: dict, split: str) -> int:
    """Split-д байгаа бүх өгөгдлийг ашиглах episode_length тооцоолно."""
    ticker = env_cfg["tickers"][0]
    splits_dir = env_cfg.get("splits_dir", "data/splits")
    df = __import__("pandas").read_parquet(
        Path(splits_dir) / split / f"{ticker}.parquet"
    )
    return max(len(df) - env_cfg["lookback"] - 1, 1)


def make_train_env(env_cfg: dict):
    """Тренинг орчин үүсгэх factory функц."""
    def _factory():
        env = PortfolioEnv(
            tickers=env_cfg["tickers"],
            split="train",
            lookback=env_cfg["lookback"],
            episode_length=env_cfg["episode_length"],
            transaction_cost=env_cfg["transaction_cost"],
            slippage=env_cfg["slippage"],
            alpha=env_cfg["alpha"],
            beta=env_cfg["beta"],
            gamma=env_cfg["gamma"],
            simple_features=env_cfg["simple_features"],
            random_start=True,
            splits_dir=env_cfg.get("splits_dir", "data/splits"),
            processed_dir=env_cfg.get("processed_dir", "data/processed"),
        )
        return Monitor(env)
    return _factory


def train(
    train_cfg_path: str = "configs/train_config.yaml",
    env_mode: str = "simple",
    env_cfg_path: str = "configs/env_config.yaml",
    run_name: str | None = None,
) -> PPO:
    """
    PPO агентийг сургаж best model-ийг models/checkpoints/-д хадгална.

    Args:
        train_cfg_path: Сургалтын тохиргооны файл
        env_mode:       "simple" эсвэл "full"
        env_cfg_path:   Орчны тохиргооны файл
        run_name:       MLflow run нэр (None бол автомат)

    Returns:
        Сургагдсан PPO загвар
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )

    train_cfg = _load_yaml(train_cfg_path)
    env_cfg = _load_yaml(env_cfg_path)[env_mode]
    ppo_cfg = train_cfg["ppo"]
    tr_cfg = train_cfg["training"]

    # MLP policy-д CPU илүү үр дүнтэй (SB3 зөвлөмж)
    device = "cpu"
    logger.info(f"Device: {device} | Mode: {env_mode}")

    tickers = env_cfg["tickers"]
    n_assets = len(tickers)

    # ── Орчнууд ──────────────────────────────────────────────────────────────────

    factory = make_train_env(env_cfg)
    vec_env = DummyVecEnv([factory] * tr_cfg["n_envs"])
    # Reward normalize хийнэ; obs нь data pipeline-д аль хэдийн z-score хийгдсэн
    vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True, gamma=ppo_cfg["gamma"])

    # Validation орчин (random_start=False — тогтмол үнэлгээний тулд)
    val_ep_len = _split_episode_length(env_cfg, "val")
    val_env = PortfolioEnv(
        tickers=tickers,
        split="val",
        lookback=env_cfg["lookback"],
        episode_length=val_ep_len,
        simple_features=env_cfg["simple_features"],
        random_start=False,
        splits_dir=env_cfg.get("splits_dir", "data/splits"),
        processed_dir=env_cfg.get("processed_dir", "data/processed"),
    )

    # Feature extractor-ийн хэмжээ
    n_features = len(val_env._feature_cols)

    # ── Загвар ───────────────────────────────────────────────────────────────────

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
        device=device,
    )

    logger.info(
        f"PPO загвар: {sum(p.numel() for p in model.policy.parameters()):,} параметр"
    )

    # ── Сургалт ──────────────────────────────────────────────────────────────────

    _run_name = run_name or f"PPO_{env_mode}"
    with mlflow.start_run(run_name=_run_name):
        mlflow.log_params({**ppo_cfg, "env_mode": env_mode, "n_assets": n_assets,
                           "n_features": n_features, "device": device})

        log_path = f"results/training_log_{_run_name}.csv"
        callback = PortfolioCallback(
            val_env=val_env,
            eval_freq=tr_cfg["eval_freq"],
            patience=tr_cfg["early_stopping_patience"],
            checkpoint_dir="models/checkpoints",
            log_path=log_path,
            verbose=1,
        )

        logger.info(f"Сургалт эхэлж байна — {ppo_cfg['total_timesteps']:,} алхам...")
        model.learn(
            total_timesteps=ppo_cfg["total_timesteps"],
            callback=callback,
            log_interval=tr_cfg["log_interval"],
            progress_bar=True,
            reset_num_timesteps=True,
        )

        # Эцсийн загвар болон VecNormalize статистик хадгалах
        model.save("models/checkpoints/final_model")
        vec_env.save("models/checkpoints/vec_normalize.pkl")
        mlflow.log_metric("best_val_sharpe", callback.best_sharpe)
        logger.info(f"Сургалт дууслаа | Best Val Sharpe: {callback.best_sharpe:.3f}")

    val_env.close()
    vec_env.close()
    return model


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="simple", choices=["simple", "full"])
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    train(env_mode=args.mode, run_name=args.run_name)
