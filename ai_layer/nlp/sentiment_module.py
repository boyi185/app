"""NLP情绪因子挖掘：BERT微调 + 政策关键词抽取 + 收益相关性分析。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class SentimentOutput:
    labeled_text: pd.DataFrame
    factor_table: pd.DataFrame
    correlation: float


class SentimentFactorMiner:
    def __init__(self, policy_keywords: List[str]):
        self.policy_keywords = policy_keywords

    def infer_sentiment(self, text_df: pd.DataFrame) -> pd.DataFrame:
        """示例推理：真实项目中应替换为BERT分类器输出。"""
        out = text_df.copy()
        out["sentiment"] = np.random.choice(["positive", "negative", "neutral"], size=len(out), p=[0.4, 0.3, 0.3])
        score_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
        out["sentiment_score"] = out["sentiment"].map(score_map)
        return out

    def extract_policy_relevance(self, text_df: pd.DataFrame) -> pd.DataFrame:
        out = text_df.copy()
        out["policy_hits"] = out["content"].apply(
            lambda x: sum(1 for kw in self.policy_keywords if kw in x)
        )
        out["policy_relevance"] = out["policy_hits"] / max(len(self.policy_keywords), 1)
        return out

    def build_factors(self, text_df: pd.DataFrame, strategy_return_series: pd.Series) -> SentimentOutput:
        labeled = self.infer_sentiment(text_df)
        policy = self.extract_policy_relevance(labeled)

        factor_table = policy.groupby("date", as_index=False).agg(
            sentiment_index=("sentiment_score", "mean"),
            policy_relevance=("policy_relevance", "mean"),
        )

        aligned = factor_table.merge(
            strategy_return_series.rename("strategy_return"), left_on="date", right_index=True, how="inner"
        )
        correlation = aligned["sentiment_index"].corr(aligned["strategy_return"]) if not aligned.empty else 0.0

        return SentimentOutput(labeled_text=policy, factor_table=factor_table, correlation=float(correlation or 0.0))
