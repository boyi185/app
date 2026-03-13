"""AI层统一配置。"""
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class DataConfig:
    train_ratio: float = 0.7
    val_ratio: float = 0.2
    test_ratio: float = 0.1
    feature_columns: List[str] = field(
        default_factory=lambda: [
            "open", "high", "low", "close", "volume", "turnover",
            "ma5", "ma20", "rsi", "macd"
        ]
    )


@dataclass
class LoRAConfig:
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj"])


@dataclass
class ModelConfig:
    input_dim: int = 10
    hidden_dim: int = 64
    n_heads: int = 4
    n_layers: int = 2
    output_dim: int = 3  # 开仓阈值、平仓阈值、仓位建议
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    early_stop_patience: int = 8


@dataclass
class RLConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    total_timesteps: int = 100_000


@dataclass
class NLPConfig:
    model_name: str = "bert-base-chinese"
    max_length: int = 256
    num_labels: int = 3
    policy_keywords: List[str] = field(default_factory=lambda: ["降准", "减税", "基建", "新能源"])


@dataclass
class RuntimeConfig:
    log_level: str = "INFO"
    benchmark: Dict[str, str] = field(
        default_factory=lambda: {
            "gpu": "NVIDIA RTX 3060 12GB 或同级",
            "cpu": "8核以上",
            "ram": "16GB+",
            "training_time": "单模块2~6小时（依赖数据规模）",
        }
    )


@dataclass
class AIConfig:
    data: DataConfig = field(default_factory=DataConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    nlp: NLPConfig = field(default_factory=NLPConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
