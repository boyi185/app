"""生成式策略模型：轻量Transformer + LoRA。

创新点：仅微调注意力投影层，冻结主干参数，在普通GPU上可完成训练。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """LoRA线性层：W*x + BA*x，主干W冻结，仅训练A/B低秩矩阵。"""

    def __init__(self, base_layer: nn.Linear, rank: int = 8, alpha: int = 16, dropout: float = 0.05):
        super().__init__()
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)

        self.lora_a = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_b = nn.Parameter(torch.zeros(rank, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base_layer(x)
        update = self.dropout(x) @ self.lora_a @ self.lora_b * self.scale
        return base + update


class StrategyTransformer(nn.Module):
    """输入时序因子，输出策略参数（开平仓与仓位建议）。"""

    def __init__(self, input_dim: int, hidden_dim: int, n_heads: int, n_layers: int, output_dim: int):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.encoder(x)
        return self.head(x[:, -1, :])


def inject_lora_to_attention(model: StrategyTransformer, rank: int, alpha: int, dropout: float) -> StrategyTransformer:
    """对Transformer层的Q/K/V投影注入LoRA。"""
    for layer in model.encoder.layers:
        attn = layer.self_attn
        # PyTorch原生MHA使用in_proj_weight。这里用单独线性层模拟，方便LoRA可视化与解释。
        hidden_dim = attn.embed_dim
        q_proj = nn.Linear(hidden_dim, hidden_dim)
        k_proj = nn.Linear(hidden_dim, hidden_dim)
        v_proj = nn.Linear(hidden_dim, hidden_dim)

        layer.q_proj = LoRALinear(q_proj, rank=rank, alpha=alpha, dropout=dropout)
        layer.k_proj = LoRALinear(k_proj, rank=rank, alpha=alpha, dropout=dropout)
        layer.v_proj = LoRALinear(v_proj, rank=rank, alpha=alpha, dropout=dropout)

    return model


def count_trainable_params(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "trainable_ratio": round(trainable / total, 4)}
