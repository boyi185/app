"""行情与文本因子的统一特征工程。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class DatasetSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


class FeaturePipeline:
    def __init__(self) -> None:
        self.scaler = StandardScaler()

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["ma5"] = out["close"].rolling(5).mean()
        out["ma20"] = out["close"].rolling(20).mean()

        delta = out["close"].diff()
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        rs = pd.Series(gain).rolling(14).mean() / (pd.Series(loss).rolling(14).mean() + 1e-9)
        out["rsi"] = 100 - (100 / (1 + rs))

        ema_fast = out["close"].ewm(span=12, adjust=False).mean()
        ema_slow = out["close"].ewm(span=26, adjust=False).mean()
        out["macd"] = ema_fast - ema_slow
        return out.dropna().reset_index(drop=True)

    def normalize(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        out = df.copy()
        out[cols] = self.scaler.fit_transform(out[cols])
        return out

    def split(self, df: pd.DataFrame, train_ratio: float, val_ratio: float) -> DatasetSplit:
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        return DatasetSplit(
            train=df.iloc[:train_end].reset_index(drop=True),
            val=df.iloc[train_end:val_end].reset_index(drop=True),
            test=df.iloc[val_end:].reset_index(drop=True),
        )

    @staticmethod
    def merge_sentiment_factor(market_df: pd.DataFrame, sentiment_df: pd.DataFrame) -> pd.DataFrame:
        """按日期对齐，将情绪指数和政策关联度拼接到市场因子中。"""
        merged = market_df.merge(sentiment_df, on="date", how="left")
        merged[["sentiment_index", "policy_relevance"]] = merged[
            ["sentiment_index", "policy_relevance"]
        ].fillna(0)
        return merged
