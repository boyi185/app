# 面向三创赛的量化交易系统 AI 层开发方案（Python 技术栈）

## 1. 总体目标与架构边界

AI层聚焦三件事：
1. **生成式策略模型**：从结构化行情和技术因子中自动生成策略规则与参数。
2. **强化学习动态优化**：使用PPO按市场状态在线调优参数，追求“收益↑、回撤↓”。
3. **NLP情绪因子挖掘**：从新闻/政策/舆情提取情绪指数与政策关联度，注入策略决策。

统一通过 `AILayerService` 对外提供接口，以对接：
- 回测层：Backtrader / VectorBT
- 风控层：PyPortfolioOpt

---

## 2. 模型选型详细说明

### 2.1 生成式策略模型（PyTorch + LoRA）
- **基础结构**：轻量 `TransformerEncoder`（2层、4头、64隐藏维）处理时序因子。
- **LoRA微调方式**：
  - 冻结主干参数；
  - 仅为注意力投影层增加低秩适配矩阵（A/B）；
  - 训练参数量显著下降，降低显存占用与训练时长。
- **输入特征**：
  - 行情：OHLCV、换手率；
  - 技术指标：MA5/MA20/RSI/MACD；
  - 扩展因子：情绪指数、政策关联度。
- **输出**：
  - 开仓条件阈值；
  - 平仓条件阈值；
  - 建议仓位。
- **训练设置**：
  - 数据划分 7:2:1；
  - 损失函数 MSE；
  - Early Stopping 防过拟合；
  - 输出训练损失曲线与验证集收益曲线（`artifacts/generator_training_curves.png`）。

### 2.2 强化学习动态优化模块（PPO）
- **算法理由**：PPO训练稳定，超参数敏感性相对较低，适合竞赛场景快速迭代。
- **状态空间**：
  - 当前持仓；
  - 行情特征向量；
  - 累计收益；
  - 风险指标（最大回撤）；
  - NLP情绪因子。
- **动作空间**：开仓、平仓、加仓、减仓（4离散动作）。
- **奖励函数**：
  - 主项：交易收益；
  - 惩罚项：最大回撤惩罚、手续费惩罚；
  - 目标：收益最大化+回撤最小化。
- **输出**：优化前后收益与最大回撤对比报告。

### 2.3 NLP情绪因子挖掘（BERT微调）
- **任务A：情绪分类**
  - 用 `bert-base-chinese` 微调三分类：正面/负面/中性；
  - 输出单条文本情绪分数并按日期聚合成市场情绪指数。
- **任务B：政策关键词抽取**
  - 关键词字典（降准、减税、基建、新能源…）；
  - 统计命中次数，构造政策关联度因子。
- **因子融合**：
  - 将 `sentiment_index` 与 `policy_relevance` 合并到行情特征；
  - 计算“情绪因子-策略收益”相关性，用于答辩展示可解释性。

---

## 3. 核心代码框架（带注释）

> 建议以 `ai_layer/` 目录为核心。

```text
ai_layer/
├── config.py
├── data/features.py
├── generative/lora_transformer.py
├── generative/train_generator.py
├── rl/trading_env.py
├── rl/ppo_optimizer.py
├── nlp/sentiment_module.py
├── integration/interface.py
└── utils/logger.py
```

### 3.1 统一入口（示例）

```python
from ai_layer import AIConfig, AILayerService

cfg = AIConfig()
service = AILayerService(cfg)

# 1) 生成式策略（区分震荡/趋势）
signal = service.generate_strategy(market_regime="trend")

# 2) PPO优化（接入交易环境后）
# tuned_signal, report = service.optimize_with_rl(env, signal)

# 3) NLP情绪因子推送
# sentiment_result = service.push_sentiment_factor(text_df, strategy_returns)

# 4) 输出给回测层/风控层
backtest_payload = service.export_for_backtest(signal)
risk_payload = service.export_for_risk_control({"volatility": 0.18, "sharpe": 1.35})
```

---

## 4. 模块集成流程图

```mermaid
flowchart TD
    A[行情数据 OHLCV+换手率] --> B[特征工程 MA/RSI/MACD 标准化]
    C[新闻/政策/舆情文本] --> D[BERT情绪分类+关键词提取]
    D --> E[情绪指数/政策关联度]
    B --> F[LoRA-Transformer生成策略参数]
    E --> F
    F --> G[PPO交易环境动态调优]
    E --> G
    G --> H[优化后策略参数]
    H --> I[回测层 Backtrader/VectorBT]
    H --> J[风控层 PyPortfolioOpt]
    F --> K[训练日志与曲线]
    G --> K
    D --> K
```

---

## 5. 关键技术难点与解决方案

1. **难点：多源异构数据对齐（分钟级行情 vs 日级新闻）**
   - 方案：按交易日聚合文本因子，使用“时间戳对齐 + 缺失值填充0 + 滑窗平滑”统一频率。

2. **难点：LoRA注入到注意力层的工程复杂度**
   - 方案：封装 `LoRALinear`，把A/B矩阵独立注册为可训练参数，同时冻结原始权重，便于参数统计与答辩演示。

3. **难点：RL训练易受噪声和奖励设计影响**
   - 方案：收益主奖励 + 回撤惩罚 + 手续费惩罚，多目标统一到标量奖励；采用PPO增强训练稳定性。

4. **难点：NLP因子可解释性弱**
   - 方案：输出政策关键词命中率、行业关联热度、情绪-收益滚动相关系数，提升展示说服力。

5. **难点：竞赛资源受限（算力/时间）**
   - 方案：小模型+LoRA+早停+混合精度；优先保证可运行闭环与可解释报告。

---

## 6. 竞赛适配（创新性 + 可行性）

### 6.1 创新点提炼（答辩可直接使用）
1. **LoRA降本微调**：仅训练注意力低秩矩阵，实现“低成本个性化策略学习”。
2. **PPO在线优化**：市场波动驱动策略参数自适应更新，不再依赖静态阈值。
3. **结构化+非结构化融合**：行情技术因子与情绪/政策因子联合决策，提升鲁棒性。
4. **统一接口工程化**：AI层可直接插拔到回测与风控，便于落地与复现。

### 6.2 可行性与硬件要求
- 推荐硬件（普通实验室可得）：
  - GPU：RTX 3060 12GB 或同级；
  - CPU：8核；
  - 内存：16GB。
- 运行效率（参考）：
  - LoRA策略模型微调：2~4小时（百万级样本）；
  - BERT情绪微调：3~6小时（10万级文本）；
  - PPO在线优化：1~2小时（10万steps）。
- 结论：在低成本设备下可完成训练与展示闭环。

---

## 7. 日志与展示材料建议

- 日志文件：`logs/ai_layer.log`，记录训练损失、策略调优前后指标、因子融合结果。
- 图表建议：
  1. 训练/验证损失曲线；
  2. 验证集收益曲线；
  3. 优化前后收益与最大回撤柱状图；
  4. 情绪指数与策略收益相关性散点图。
- 展示顺序建议：
  - 问题痛点 → AI三模块方案 → 创新点 → 性能对比 → 可落地性证明。
