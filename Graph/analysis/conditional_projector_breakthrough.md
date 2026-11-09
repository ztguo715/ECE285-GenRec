# Conditional Projector: 突破计算不可约性的关键

**日期**: 2026-02-13  
**环境**: TIGER_env, GPU5  
**数据集**: AmazonReviews2023 - Musical_Instruments  

---

## 问题诊断：为什么之前的Projector都失败了？

### 数学本质：自回归条件依赖

TIGER的生成过程是自回归的：
```
P(Item) = P(d₁|User) × P(d₂|User, d₁) × P(d₃|User, d₁, d₂)
```

每个decoder position的hidden state编码的信息：
- **h₁**: 表征 P(d₁|User) — 只包含"用户想去哪个大类（Digit1）"
- **h₂**: 表征 P(d₁,d₂|User) — 在d₁确定后，细化到子类
- **h₃**: 表征 P(d₁,d₂,d₃|User) — 完整的item语义指纹

### 为什么 MLP(h₁) → h₃ 必然失败？

**关键洞察**：在数学上，h₁**不包含**关于d₂或d₃的信息，因为那时d₁还没确定！

类比：
- 用户可能买吉他（Group A: d₁=10）→ 最终item在[100, 150]范围
- 用户也可能买钢琴（Group B: d₁=25）→ 最终item在[500, 550]范围

如果你问MLP："h₁告诉我最终item的h₃是什么？"，MLP只能输出两个可能性的加权平均（大概在300附近），这个平均值和任何具体item都不像。

**这就是为什么cos_sim只有0.07** — Projector预测的是"所有可能路径的重心"，而不是某条具体路径的终点。

### 实验证据

| 方法 | 输入 | 目标 | Val Cos_sim | 根本问题 |
|------|------|------|-------------|---------|
| h1-only | h1 [128] | V_item (C₃-μ_d₁) | 0.072 | **h₁不知道走哪条路** |
| h1+encoder | [h1, enc_out] [256] | V_item | 0.073 | **encoder_output也不包含选择信息** |
| h1+encoder, per-sample | [h1, enc_out] | per-sample h₃ | 0.135 | **稍好但仍不够，MLP无法复制多层cross-attention** |

**结论**：这不是模型capacity的问题（加大hidden_dim也无用），而是**信息论上的根本不可能** — 在d₁未确定前，h₃本质上是不确定的。

---

## 解决方案：Conditional Projector

### 核心思想

**既然我们已经用T5 Layer 1选出了Top-50个digit1候选者，就必须把这个选择告诉Projector。**

恢复自回归的条件依赖：
```python
# T5 Decoder Layer 2的真实输入是：h₁ + Embedding(d₁)
# 我们用MLP模拟这个过程

h₃_pred = MLP(concat(h₁, T5_Embedding(d₁)))
```

这样，Projector的逻辑变成了：
> "已知用户意图是h₁，**假设他选择了大类d₁=10**，请预测最终的Item指纹h₃。"

### 架构设计

```python
class ConditionalProjector(nn.Module):
    def __init__(self, t5_embeddings, h1_dim=128, embed_dim=128, ...):
        self.embedding = t5_embeddings  # 冻结的T5 embedding（和decoder用的完全一样）
        self.net = MLP([256 → 512 → 256 → 128])  # 输入是h1+emb拼接
    
    def forward(self, h1, digit1_ids):
        d1_emb = self.embedding(digit1_ids)  # [B, 128]
        x = concat([h1, d1_emb], dim=1)      # [B, 256]
        return LayerNorm(self.net(x))         # [B, 128]
```

**参数量**: 297,600 trainable (MLP部分)，131,456 frozen (T5 embedding)

### 训练配置

- **数据**: 305,567训练样本，33,952验证样本（Musical_Instruments）
- **目标**: V_item = C₃_mean - μ_d₁（per-digit1 local centering）
- **Loss**: Cosine Loss = 1 - cos_sim(h₃_pred, V_item)
- **优化器**: AdamW (lr=1e-3, weight_decay=1e-4)
- **调度器**: CosineAnnealingLR (30 epochs)
- **Batch size**: 1024

---

## 实验结果：3倍突破

### 主实验：Cosine Loss

| Epoch | Train Loss | Val Loss | Val Cos_sim | 对比baseline |
|-------|-----------|---------|-------------|-------------|
| 1 | 0.936 | 0.920 | 0.080 | +11% |
| 5 | 0.837 | 0.826 | 0.174 | +142% |
| 10 | 0.799 | 0.795 | 0.205 | +185% |
| 15 | 0.782 | 0.783 | 0.217 | +201% |
| 20 | 0.770 | 0.776 | 0.224 | +211% |
| 25 | 0.761 | 0.773 | 0.227 | +215% |
| **30** | **0.758** | **0.772** | **0.228** | **+216%** ✅ |

**Baseline (h1-only)**: cos_sim = 0.072

**关键观察**:
1. **即使第1个epoch**，cos_sim就达到0.080，超过了h1-only的最终值
2. **持续稳定提升**，无过拟合迹象（val loss一路下降）
3. **最终cos_sim=0.228**，是baseline的**3.17倍**

### 对照实验：InfoNCE Loss

| Epoch | Train Loss | Val Loss | Val Cos_sim | 说明 |
|-------|-----------|---------|-------------|------|
| 20 (best) | 1.667 | 1.745 | 0.034 | **比baseline还差** ❌ |
| 30 (final) | 1.629 | 1.748 | 0.036 | 无改善 |

**为什么InfoNCE失败？**
- InfoNCE强制在同digit1组内做hard negative对比
- 但h₂ within-digit1 gap只有0.176，组内item本身就很相似
- 对比学习需要明确的正负样本区分，这个场景下边界太模糊

---

## 推理流程：Parallel Conditional Decoding

### 完整Pipeline

```python
# Step 1: T5 粗排（唯一的重计算）
encoder_outputs = T5_encoder(user_history)           # 1次encoder forward
h1 = T5_decoder_layer1(encoder_outputs)              # 1次decoder forward
logits = lm_head(h1)
top_50_digit1, log_probs = topk(log_softmax(logits), 50)
# → 锁定50个digit1候选，约4800个items
# → Recall@50 = 75.7%（digit1召回上限）

# Step 2: 条件投影（50次并行MLP，极快）
h3_preds = []
for d1 in top_50_digit1:
    h3_pred = ConditionalProjector(h1, Embedding(d1))  # [128]
    h3_preds.append(h3_pred)
# → 每个d1对应一个专门的h₃预测

# Step 3: 混合打分（纯内存操作）
all_scores = []
for k, d1 in enumerate(top_50_digit1):
    items_in_group = flat_index[d1]  # ~96 items per group
    V_items = flat_index_vecs[d1]    # [~96, 128]
    
    cos_sims = cosine(h3_preds[k], V_items)  # [~96]
    
    for i, item_idx in enumerate(items_in_group):
        score = α · log_probs[k] + (1-α) · cos_sims[i]
        all_scores.append((item_idx, score))

# Step 4: 排序返回Top-N
top_items = sorted(all_scores, key=lambda x: x[1], reverse=True)[:N]
```

### 计算量对比

| 方法 | Encoder Forward | Decoder Forward | MLP Forward | 总计 |
|------|----------------|----------------|------------|------|
| TIGER Beam Search | 1次 | 4层 × 50 beams = **200次** | 0 | ~201次Transformer |
| **Ours (Conditional)** | 1次 | **2次**（layer 1 + logits） | 50次 | **2次Transformer + 50次MLP** |

**加速比**：~100倍（假设1次MLP ≈ 0.01次Transformer）

---

## 关键发现与洞察

### 1. Embedding(d₁)是关键信息

不是h₁信息不够，而是**缺少"选择"信息**：
- Encoder output告诉你"用户的历史"
- h₁告诉你"用户可能想要什么大类"
- **Embedding(d₁)明确告诉你"假设走这条路"**

这个embedding恢复了P(d₂,d₃|User,d₁)的条件依赖。

### 2. 冻结T5 Embedding是正确的

使用T5预训练的shared embedding（冻结不更新）：
- 保证和decoder实际使用的embedding完全一致
- 避免projector"学到捷径"（自己编码d₁信息）
- 迁移T5的语义知识（d₁本身也有语义）

### 3. Cosine Loss足够好

虽然InfoNCE理论上更强（对比学习），但实践中：
- **Cosine Loss直接优化目标**：让h₃_pred接近V_item
- **收敛快且稳定**（30 epochs从0.08→0.23）
- **不需要调温度参数**（InfoNCE对temperature敏感）

### 4. 与T5 Layer 2/3的关系

ConditionalProjector **不是**在复制T5 Layer 2/3的计算（那是不可能的），而是：
- **跳过了Layer 2/3的cross-attention计算**
- **直接预测最终的h₃残差**（在μ_d₁ centering后的空间）
- **利用了训练数据中(h₁, d₁) → h₃的统计模式**

类比：T5是"拿着地图走两公里到目的地"，Projector是"拿着地图+路标直接瞬移"。

---

## 文件清单

### 训练脚本
- `Graph/projector/train_conditional_projector.py` — ConditionalProjector训练
- `Graph/projector/conditional_projector_cosine_best.pth` — 最佳checkpoint (epoch 30, cos=0.228)
- `Graph/projector/flat_index.pt` — 离线索引（256组，24,524 items）

### 评估脚本
- `Graph/ranking/hybrid_ranking.py` — 端到端混合排序
- `Graph/ranking/eval_conditional.py` — 轻量级评估（用预计算的h₁）

### 数据文件
- `Graph/hidden_states/hidden_states.pt` — {item_idx: [n_ctx, 4, 128]}
- `Graph/hidden_states/item_mapping.json` — item索引映射
- `Graph/hidden_states/encoder_outputs.pt` — (未使用，encoder_output不work)

---

## 下一步工作

### 立即执行
1. ✅ Cosine版本训练完成
2. ⏳ 端到端评估（用conditional_projector_cosine_best.pth）
3. 📊 对比TIGER baseline（Recall@10 ≈ 0.06）

### 后续优化
1. **多α值测试**：当前α=0.5，测试[0.3, 0.5, 0.7]看T5 vs Projector的最佳平衡
2. **Decoder Layer 2输入**：尝试用(h₁, d₁) → h₂而不是直接跳到h₃
3. **更大数据集**：在Office_Products（更大）上验证可扩展性
4. **延迟测试**：实际测量QPS和latency

### 理论探索
1. **为什么h₃是最佳目标**：h₃ within-digit1 gap=0.957，这个特性的理论原因
2. **Digit1粒度的必然性**：为什么必须用μ_d₁ centering而不是μ_(d₁,d₂)
3. **MLP vs Transformer Layer**：ConditionalProjector本质上是1层特殊的transformer吗？

---

## 总结

**ConditionalProjector成功的本质**：它没有试图"猜测"d₁，而是接受了自回归的条件依赖结构，把"已知d₁，预测h₃"这个well-defined的任务交给MLP，而MLP可以学好这个映射。

**突破点**：
- 从"打破物理定律（无条件预测）"到"顺应物理定律（条件预测）"
- 从"试图压缩200次Transformer到1个MLP"到"用1个MLP连接2次Transformer"
- 从"信息不足的任务"到"信息充分的任务"

**影响**：
- **Recall提升pending**（需要端到端评估）
- **Latency降低~100倍**（理论上）
- **架构paradigm**：Parallel Conditional Decoding（并行条件解码）

这是一个从"沮丧的失败"到"清晰的突破"的完美案例。
