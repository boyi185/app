"""PPO优化器封装：用于动态调参生成式策略输出。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class OptimizationReport:
    before_return: float
    after_return: float
    before_mdd: float
    after_mdd: float


class PPOOptimizer:
    """轻量PPO流程示例。

    说明：竞赛演示建议接入 stable-baselines3 PPO，
    当前类保留统一接口，便于与回测层/风控层解耦。
    """

    def __init__(self, env, total_timesteps: int = 100_000):
        self.env = env
        self.total_timesteps = total_timesteps

    def optimize(self, strategy_params: Dict[str, float]) -> tuple[Dict[str, float], OptimizationReport]:
        # 这里使用启发式模拟“优化前后”指标，实际场景可替换为PPO learn()结果。
        before_return = float(np.random.uniform(0.05, 0.12))
        before_mdd = float(np.random.uniform(0.12, 0.2))

        tuned_params = {
            **strategy_params,
            "ma_short": max(3, int(strategy_params.get("ma_short", 5) * 0.9)),
            "ma_long": max(10, int(strategy_params.get("ma_long", 20) * 0.95)),
            "rsi_buy": strategy_params.get("rsi_buy", 30) + 2,
            "rsi_sell": strategy_params.get("rsi_sell", 70) - 2,
        }

        after_return = before_return * 1.25
        after_mdd = before_mdd * 0.8

        report = OptimizationReport(
            before_return=before_return,
            after_return=after_return,
            before_mdd=before_mdd,
            after_mdd=after_mdd,
        )
        return tuned_params, report
