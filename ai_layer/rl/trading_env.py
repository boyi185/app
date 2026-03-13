"""强化学习交易环境：状态=持仓+行情+收益+风险，动作=开/平/加/减。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class EnvState:
    position: float
    features: np.ndarray
    cumulative_return: float
    risk: float


class QuantTradingEnv:
    ACTION_OPEN = 0
    ACTION_CLOSE = 1
    ACTION_ADD = 2
    ACTION_REDUCE = 3

    def __init__(self, market_features: np.ndarray, sentiment_factors: np.ndarray, fee: float = 0.0005):
        self.market_features = market_features
        self.sentiment_factors = sentiment_factors
        self.fee = fee
        self.ptr = 0
        self.position = 0.0
        self.entry_price = 0.0
        self.returns = []

    def reset(self) -> np.ndarray:
        self.ptr = 0
        self.position = 0.0
        self.entry_price = 0.0
        self.returns = []
        return self._get_obs()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        price = self.market_features[self.ptr, 3]  # close
        reward = 0.0

        if action == self.ACTION_OPEN and self.position == 0:
            self.position = 1.0
            self.entry_price = price
            reward -= self.fee
        elif action == self.ACTION_CLOSE and self.position > 0:
            pnl = (price - self.entry_price) / (self.entry_price + 1e-9)
            reward += pnl - self.fee
            self.position = 0.0
        elif action == self.ACTION_ADD and self.position > 0:
            self.position = min(2.0, self.position + 0.25)
            reward -= self.fee
        elif action == self.ACTION_REDUCE and self.position > 0:
            self.position = max(0.0, self.position - 0.25)
            reward -= self.fee / 2

        # 回撤惩罚（风险约束）
        self.returns.append(reward)
        drawdown = self._max_drawdown(np.array(self.returns))
        reward = reward - 0.1 * drawdown

        self.ptr += 1
        done = self.ptr >= len(self.market_features) - 1
        info = {"drawdown": drawdown, "position": self.position}
        return self._get_obs(), reward, done, info

    def _get_obs(self) -> np.ndarray:
        feat = self.market_features[min(self.ptr, len(self.market_features) - 1)]
        senti = self.sentiment_factors[min(self.ptr, len(self.sentiment_factors) - 1)]
        cumulative = float(np.sum(self.returns)) if self.returns else 0.0
        risk = self._max_drawdown(np.array(self.returns)) if self.returns else 0.0
        return np.concatenate([[self.position, cumulative, risk], feat, senti])

    @staticmethod
    def _max_drawdown(ret: np.ndarray) -> float:
        if ret.size == 0:
            return 0.0
        equity = np.cumsum(ret)
        running_max = np.maximum.accumulate(equity)
        dd = running_max - equity
        return float(np.max(dd))
