"""生成式策略模型训练器，包含7:2:1切分、MSE、早停、曲线输出。"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ai_layer.generative.lora_transformer import StrategyTransformer


class EarlyStopping:
    def __init__(self, patience: int = 8):
        self.patience = patience
        self.best = float("inf")
        self.wait = 0

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best:
            self.best = val_loss
            self.wait = 0
            return False
        self.wait += 1
        return self.wait >= self.patience


def train_strategy_model(
    model: StrategyTransformer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    patience: int,
    out_dir: str = "artifacts",
) -> Dict[str, List[float]]:
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    early_stopper = EarlyStopping(patience)

    history = {"train_loss": [], "val_loss": [], "val_return": []}

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for x, y in train_loader:
            pred = model(x)
            loss = criterion(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        val_returns = []
        with torch.no_grad():
            for x, y in val_loader:
                pred = model(x)
                loss = criterion(pred, y)
                val_losses.append(loss.item())
                # 示例：将策略输出映射为验证集收益(竞赛中可替换为回测收益)
                val_returns.append(pred[:, 0].mean().item() - pred[:, 1].mean().item())

        train_loss = sum(train_losses) / max(len(train_losses), 1)
        val_loss = sum(val_losses) / max(len(val_losses), 1)
        val_return = sum(val_returns) / max(len(val_returns), 1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_return"].append(val_return)

        if early_stopper.step(val_loss):
            break

    _plot_curves(history, out_dir)
    return history


def _plot_curves(history: Dict[str, List[float]], out_dir: str) -> None:
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="train_mse")
    plt.plot(history["val_loss"], label="val_mse")
    plt.legend()
    plt.title("Loss Curve")

    plt.subplot(1, 2, 2)
    plt.plot(history["val_return"], label="val_strategy_return")
    plt.legend()
    plt.title("Validation Return Curve")

    plt.tight_layout()
    plt.savefig(Path(out_dir) / "generator_training_curves.png", dpi=200)
    plt.close()
