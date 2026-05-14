"""PortfolioEnv-ийн unit болон интеграц тестүүд."""
import numpy as np
import pytest

from envs.portfolio_env import PortfolioEnv, _softmax

# Тест ажиллуулах тикерүүд (бага тоо — хурдан)
TEST_TICKERS = ["AAPL", "MSFT", "SPY"]
ENV_KWARGS = dict(
    tickers=TEST_TICKERS,
    split="train",
    lookback=10,
    episode_length=20,
    simple_features=True,
    random_start=False,
)


@pytest.fixture
def env():
    """Тест орчин үүсгэнэ."""
    e = PortfolioEnv(**ENV_KWARGS)
    yield e
    e.close()


# ── _softmax тест ────────────────────────────────────────────────────────────────

def test_softmax_sums_to_one():
    x = np.array([1.0, 2.0, 3.0])
    assert abs(_softmax(x).sum() - 1.0) < 1e-6


def test_softmax_all_positive():
    x = np.array([-5.0, 0.0, 5.0])
    assert (_softmax(x) >= 0).all()


def test_softmax_stable_large_values():
    x = np.array([1000.0, 1001.0, 1002.0])
    result = _softmax(x)
    assert np.isfinite(result).all()
    assert abs(result.sum() - 1.0) < 1e-6


# ── Observation / Action space тест ─────────────────────────────────────────────

def test_observation_space_shape(env):
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape


def test_observation_dtype_float32(env):
    obs, _ = env.reset()
    assert obs.dtype == np.float32


def test_action_space_shape(env):
    assert env.action_space.shape == (len(TEST_TICKERS) + 1,)


def test_observation_in_space(env):
    obs, _ = env.reset()
    # Хязгааргүй space тул dtype болон хэмжээгээр шалгана
    assert obs.shape == env.observation_space.shape
    assert np.isfinite(obs).all()


# ── reset() тест ─────────────────────────────────────────────────────────────────

def test_reset_returns_correct_types(env):
    obs, info = env.reset()
    assert isinstance(obs, np.ndarray)
    assert isinstance(info, dict)


def test_reset_portfolio_value(env):
    _, info = env.reset()
    assert info["portfolio_value"] == env.initial_capital


def test_reset_weights_sum_to_one(env):
    _, info = env.reset()
    assert abs(info["weights"].sum() - 1.0) < 1e-5


def test_reset_starts_all_cash(env):
    _, info = env.reset()
    # Мөнгөн хөрөнгийн жин (сүүлийн элемент) 1.0 байх ёстой
    assert abs(info["weights"][-1] - 1.0) < 1e-5


# ── step() тест ──────────────────────────────────────────────────────────────────

def test_step_returns_five_values(env):
    env.reset()
    result = env.step(env.action_space.sample())
    assert len(result) == 5  # obs, reward, terminated, truncated, info


def test_step_obs_shape(env):
    env.reset()
    obs, *_ = env.step(env.action_space.sample())
    assert obs.shape == env.observation_space.shape


def test_step_reward_is_finite(env):
    env.reset()
    _, reward, *_ = env.step(env.action_space.sample())
    assert np.isfinite(reward)


def test_step_weights_sum_to_one(env):
    env.reset()
    _, _, _, _, info = env.step(env.action_space.sample())
    assert abs(info["weights"].sum() - 1.0) < 1e-4


def test_step_increments_step_count(env):
    env.reset()
    for i in range(3):
        _, _, _, _, info = env.step(env.action_space.sample())
    assert info["step"] == 3


# ── Эпизодын дуусах тест ─────────────────────────────────────────────────────────

def test_episode_terminates_after_episode_length(env):
    env.reset()
    terminated = False
    for _ in range(env.episode_length):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
    assert terminated or truncated


def test_truncated_is_always_false(env):
    env.reset()
    _, _, _, truncated, _ = env.step(env.action_space.sample())
    assert truncated is False


# ── Шагналын функцийн тест ───────────────────────────────────────────────────────

def test_zero_transaction_cost_no_tc_penalty():
    """TC=0 үед гүйлгээний торгууль тооцоогдохгүй."""
    env = PortfolioEnv(**{**ENV_KWARGS, "transaction_cost": 0.0, "slippage": 0.0, "beta": 0.0})
    env.reset()
    # Equal weight action
    action = np.ones(len(TEST_TICKERS) + 1, dtype=np.float32)
    _, reward, _, _, info = env.step(action)
    assert info["transaction_cost"] == 0.0
    env.close()


def test_portfolio_value_decreases_with_high_tc():
    """Өндөр TC-тэй үед портфолийн утга буурна."""
    env = PortfolioEnv(**{**ENV_KWARGS, "transaction_cost": 0.1, "slippage": 0.05})
    env.reset()
    # Хамгийн их turnover: бүх мөнгөн хөрөнгөөс хөрөнгөд шилжих
    action = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    _, _, _, _, info = env.step(action)
    assert info["portfolio_value"] < env.initial_capital
    env.close()


# ── Санамсаргүй агентийн sanity check ───────────────────────────────────────────

def test_random_agent_completes_episode(env):
    """Санамсаргүй агент орчинд алдаагүй ажиллах ёстой."""
    env.reset(seed=42)
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated):
        action = env.action_space.sample()
        _, _, terminated, truncated, _ = env.step(action)
        steps += 1
    assert steps > 0


def test_random_agent_sharpe_is_finite(env):
    """Санамсаргүй агентийн returns тооцоолоход алдаа гарахгүй."""
    env.reset(seed=0)
    returns = []
    terminated = truncated = False
    while not (terminated or truncated):
        _, _, terminated, truncated, info = env.step(env.action_space.sample())
        returns.append(info["portfolio_return"])
    assert all(np.isfinite(r) for r in returns)
