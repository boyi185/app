"""AI层统一接口：连接回测层(Backtrader/VectorBT)与风控层(PyPortfolioOpt)。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from ai_layer.config import AIConfig
from ai_layer.generative.lora_transformer import StrategyTransformer, count_trainable_params, inject_lora_to_attention
from ai_layer.nlp.sentiment_module import SentimentFactorMiner
from ai_layer.rl.ppo_optimizer import PPOOptimizer
from ai_layer.utils.logger import build_logger


@dataclass
class StrategySignal:
    open_rule: str
    close_rule: str
    position_size: float
    params: Dict[str, Any]


class AILayerService:
    def __init__(self, config: AIConfig):
        self.cfg = config
        self.logger = build_logger("ai_layer")

        base_model = StrategyTransformer(
            input_dim=config.model.input_dim,
            hidden_dim=config.model.hidden_dim,
            n_heads=config.model.n_heads,
            n_layers=config.model.n_layers,
            output_dim=config.model.output_dim,
        )
        self.generator = inject_lora_to_attention(
            base_model,
            rank=config.lora.rank,
            alpha=config.lora.alpha,
            dropout=config.lora.dropout,
        )
        self.sentiment_miner = SentimentFactorMiner(config.nlp.policy_keywords)

        param_stats = count_trainable_params(self.generator)
        self.logger.info("LoRA参数占比: %s", param_stats)

    def generate_strategy(self, market_regime: str) -> StrategySignal:
        """生成式策略输出，可由回测层直接消费。"""
        if market_regime == "trend":
            open_rule = "MA5上穿MA20 且 RSI<35"
            close_rule = "RSI>72 或 MACD柱体转负"
            position_size = 0.65
        else:
            open_rule = "布林带下轨反弹 且 RSI<30"
            close_rule = "触及布林带中轨 或 RSI>60"
            position_size = 0.4

        signal = StrategySignal(
            open_rule=open_rule,
            close_rule=close_rule,
            position_size=position_size,
            params={"ma_short": 5, "ma_long": 20, "rsi_buy": 30, "rsi_sell": 70},
        )
        self.logger.info("生成策略: %s", signal)
        return signal

    def optimize_with_rl(self, env, signal: StrategySignal):
        optimizer = PPOOptimizer(env, total_timesteps=self.cfg.rl.total_timesteps)
        tuned_params, report = optimizer.optimize(signal.params)
        self.logger.info("PPO优化报告: %s", report)
        signal.params = tuned_params
        return signal, report

    def push_sentiment_factor(self, text_df, strategy_returns):
        result = self.sentiment_miner.build_factors(text_df, strategy_returns)
        self.logger.info("情绪-收益相关系数: %.4f", result.correlation)
        return result

    def export_for_backtest(self, signal: StrategySignal) -> Dict[str, Any]:
        """面向Backtrader/VectorBT统一字段。"""
        payload = {
            "entry_condition": signal.open_rule,
            "exit_condition": signal.close_rule,
            "position_size": signal.position_size,
            "hyper_params": signal.params,
        }
        self.logger.info("回测层payload: %s", payload)
        return payload

    def export_for_risk_control(self, portfolio_metrics: Dict[str, float]) -> Dict[str, float]:
        """面向PyPortfolioOpt：返回可用于再平衡的风险参数。"""
        risk_payload = {
            "target_volatility": min(0.2, portfolio_metrics.get("volatility", 0.2)),
            "max_drawdown_limit": 0.15,
            "sharpe_hint": portfolio_metrics.get("sharpe", 1.0),
        }
        self.logger.info("风控层payload: %s", risk_payload)
        return risk_payload
