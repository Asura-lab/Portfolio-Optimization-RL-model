"""SB3-тэй нийцэх custom feature extractor: market branch + portfolio branch."""
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class PortfolioExtractor(BaseFeaturesExtractor):
    """
    Observation-ийг хоёр салаа боловсруулдаг feature extractor.

    Market branch  : lookback×N×F → MLP → 128
    Portfolio branch: N+1+2       → MLP →  64
    Trunk          : concat → features_dim
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        n_assets: int,
        lookback: int,
        n_features: int,
        features_dim: int = 256,
    ) -> None:
        super().__init__(observation_space, features_dim=features_dim)

        self._market_dim = lookback * n_assets * n_features
        self._portfolio_dim = observation_space.shape[0] - self._market_dim

        self.market_net = nn.Sequential(
            nn.Linear(self._market_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.portfolio_net = nn.Sequential(
            nn.Linear(self._portfolio_dim, 64),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(128 + 64, features_dim),
            nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Market features болон portfolio state-ийг тусад нь боловсруулж нэгтгэнэ."""
        market = obs[:, : self._market_dim]
        portfolio = obs[:, self._market_dim :]
        return self.trunk(torch.cat([self.market_net(market), self.portfolio_net(portfolio)], dim=1))
