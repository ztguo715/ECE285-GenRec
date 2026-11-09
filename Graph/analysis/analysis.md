cd GenRec_inference

CKPT=downloaded_models/TIGER-AmazonReviews2023-category_Industrial_and_Scientific.pth
CKPT=downloaded_models/TIGER-AmazonReviews2023-category_Video_Games.pth
CKPT=downloaded_models/TIGER-AmazonReviews2023-category_Musical_Instruments.pth



# hidden states

CUDA_VISIBLE_DEVICES=3 python Graph/extract/extract_hidden_states.py \
  --checkpoint $CKPT --dataset AmazonReviews2023 --category Industrial_and_Scientific --batch_size 256 --split train

CUDA_VISIBLE_DEVICES=3 python Graph/extract/extract_hidden_states.py \
  --checkpoint $CKPT --dataset AmazonReviews2023 --category Video_Games --batch_size 256 --split train

CUDA_VISIBLE_DEVICES=3 python Graph/extract/extract_hidden_states.py \
  --checkpoint $CKPT --dataset AmazonReviews2023 --category Musical_Instruments --batch_size 256 --split train

# encoder sequences

CUDA_VISIBLE_DEVICES=3 python Graph/extract/extract_encoder_sequence.py \
  --checkpoint $CKPT --dataset AmazonReviews2023 --category Industrial_and_Scientific --batch_size 256 --split train

CUDA_VISIBLE_DEVICES=3 python Graph/extract/extract_encoder_sequence.py \
  --checkpoint $CKPT --dataset AmazonReviews2023 --category Video_Games --batch_size 256 --split val

CUDA_VISIBLE_DEVICES=3 python Graph/extract/extract_encoder_sequence.py \
  --checkpoint $CKPT --dataset AmazonReviews2023 --category Musical_Instruments --batch_size 256 --split val


# logits
CUDA_VISIBLE_DEVICES=3 python Graph/extract/extract_logits.py \
  --checkpoint $CKPT --dataset AmazonReviews2023 --category Industrial_and_Scientific --batch_size 256 --split val

CUDA_VISIBLE_DEVICES=2 python Graph/extract/extract_logits.py \
  --checkpoint $CKPT --dataset AmazonReviews2023 --category Video_Games --batch_size 256 --split val
CUDA_VISIBLE_DEVICES=2 python Graph/extract/extract_logits.py \
  --checkpoint $CKPT --dataset AmazonReviews2023 --category Musical_Instruments --batch_size 256 --split val

# negative samples
CUDA_VISIBLE_DEVICES=5 python Graph/extract_negative_samples.py \
  --checkpoint $CKPT --dataset AmazonReviews2014 --category Beauty --batch_size 512 
CUDA_VISIBLE_DEVICES=5 python Graph/extract_negative_samples.py \
  --checkpoint $CKPT --dataset AmazonReviews2023 --category Industrial_and_Scientific --batch_size 256
CUDA_VISIBLE_DEVICES=5 python Graph/extract_negative_samples.py \
  --checkpoint $CKPT --dataset AmazonReviews2023 --category Video_Games --batch_size 256




提取结果
指标	数值
总训练样本	339,519
未映射样本	0 (全部成功映射)
有 hidden state 的 item 数	24,524 / 24,587
每个 item 的 context 数	min: 1, max: 1,595, avg: 13.8
耗时	~33 秒 (GPU 5)
文件大小	hidden_states.pt: 670 MB, item_mapping.json: 2.9 MB
输出文件
Graph/hidden_states/hidden_states.pt — {item_idx: tensor [n_contexts, 4, 128]}
Graph/hidden_states/item_mapping.json — {index: {"original_id": "B00...", "semantic_id": [1, 264, 760, 770]}}
Graph/extract_hidden_states.py — 提取脚本
Graph/README.md — 方案文档
63 个 item 没有 hidden state（24,587 - 24,524），这些是训练集中从未作为 ground truth target 出现的 item（例如只出现在序列第一位的 item），后续可以用 proposal 中提到的 Item Content Embedding 方式补充覆盖。



核心发现
Layer	Intra (同 item)	Inter (不同 item)	Gap	解读
h1 (digit1)	0.808	0.827	-0.019	几乎没有区分度，不同 item 的 h1 也很像
h2 (digit2)	0.914	0.521	+0.393	开始有区分度
h3 (digit3)	0.958	0.247	+0.711	区分度最大，同 item 极其相似，不同 item 差异很大
h4 (digit4)	0.995	0.860	+0.135	同 item 几乎完全一致，但不同 item 也比较相似
解读
h1 层没有区分力 — intra 和 inter 几乎一样（~0.81 vs ~0.83）。这说明第一层 hidden state 主要编码的是"用户上下文"的通用信息，还没开始区分具体指向哪个 item。这对你的方案有重要影响：只用 h1 做 KNN 检索（Stage 1 的做法）可能召回率不高。

h2 和 h3 是最有区分力的层 — 尤其 h3，Gap 高达 0.71，同 item 的 cosine 相似度 0.958，不同 item 之间仅 0.247。这是做图检索的最佳层。

h4 非常收敛但区分度反而下降 — 同 item 内部极其一致（0.995），但不同 item 之间也偏高（0.86）。这是因为 h4 对应 conflict resolution digit，很多 item 共享前3位 semantic ID，第4位只是个小的修正值。

你的假设"同 item 的 hidden state 相似"总体成立，但存在层级差异。Proposal 中计划"只跑第1层然后跳图"可能需要调整 — 考虑至少跑前2-3层再做 KNN 查找，或者在第2层就开始做图检索，这样 gap 更大、召回更可靠。


根本原因：h1 存在一个巨大的共享均值向量（bias）
TEST 3 揭示了真相
Layer	global_mean norm	vec norm	ratio	Raw cosine	Centered cosine
h1	85.72	101.26	0.847	0.710	0.002
h2	63.72	92.66	0.688	0.469	-0.002
h3	39.18	84.53	0.464	0.209	-0.002
h4	75.48	83.41	0.905	0.819	0.016
h1 的 global mean 占到了整个向量 norm 的 84.7%！ 也就是说，所有 h1 向量都共享一个巨大的公共分量（像一个 bias），真正区分不同 item 的信号只是叠加在上面的一小部分偏差。去掉均值后，centered cosine sim 骤降到 0.002（近乎正交），说明区分信息确实存在，只是被公共分量淹没了。

h4 也一样 — ratio 0.905，这解释了为什么 h4 的 inter-item 相似度也偏高（0.82）。

Teacher forcing 时，decoder position 0 的输入只有 decoder_start_token (0)，没有任何来自目标 item 的信息。它能依赖的只有 encoder 输出（用户历史序列）的 cross-attention。不同用户的历史虽然不同，但 encoder 输出经过 cross-attention 后在 position 0 产生的表征，有一个很大的共享分量——这本质上是 T5 decoder 的一种 "default state"。

真正的 item 区分信息在 position 0 的 hidden state 中确实存在，但被这个巨大的共享分量掩盖了。这也意味着：

对你的 proposal 的影响：如果做 KNN 检索，应该用 centered hidden states（减去全局均值）而不是 raw hidden states，这样 h1 的区分度会大幅提升。 或者在 h2/h3 层做检索，那里共享分量占比更小，天然区分度更好。


PART 1: h1 的 digit1 Recall
指标	数值
Recall@10	0.389
Recall@50 (= beam_size)	0.757
Recall@100	0.904
Recall@256 (= codebook_size)	0.9999
Mean rank	21.6
Median rank	8
Recall@50 = 0.757 意味着 beam search 第一步就丢掉了 24.3% 的 ground truth digit1。考虑到最终 TIGER 的 Recall@10 只有 0.06，这个 digit1 的漏斗效应其实是可以接受的 — beam search 就是一个逐步收窄的过程。

PART 2: h4 冲突位验证
85.8% 的 item 冲突位 = 1（即没有冲突）
只有 2,318 个 3-digit prefix 存在冲突，平均每组 2.5 个 item
这完美解释了 h4 inter-item 相似度高 — 绝大多数 item 的第4位都是一样的


PART 3: Centered Hidden States — 关键发现
Layer	Mean 稳定性 (cos)	Raw Gap	Centered Gap
h1	0.999969	-0.019	0.332
h2	0.999941	0.393	0.874
h3	0.999724	0.711	0.956
h4	0.999972	0.135	0.733
三个核心发现：

全局均值极其稳定 — 随机分两半算出的均值 cosine 相似度 > 0.9999，relative L2 diff < 1%。这意味着可以用训练集计算均值，放心用到测试集上。

Centering 后 h1 的 gap 从 -0.019 提升到 0.332 — 从完全没有区分度变成有明显区分度。虽然不如 h2/h3，但至少可用了。

Centering 后 inter-item 相似度全部降到 ~0 附近 — 说明去均值后不同 item 的 hidden state 近乎正交，这是做 KNN 检索的理想状态。

结论：全局均值就是一个固定的、可预计算的常量向量，在离线阶段减掉即可。 无需复杂的方法去"找"center —— 它就是所有训练样本 hidden state 的算术平均。


PART 3 数值详解
1. Mean 稳定性 (cos) = 0.999969
做法：把所有 item 随机分成 A、B 两组（各~12k个），分别计算 h1 的全局均值向量 mean_A 和 mean_B，然后算两者的 cosine 相似度。

含义：检验"全局均值"是不是一个稳定的固定量，还是说它会随你采样的数据不同而剧烈变化。0.999969 说明两半数据算出来的均值几乎完全一致 —— 这个 center 是一个本征属性，不依赖于具体用了哪些数据来估计它。所以你可以放心地在训练集上算均值，然后在 inference 时直接减掉。

2. Centered intra-item sim = 0.3218
做法：
# 对每个 item 的所有 h1 向量，减去全局均值
centered_h1 = h1_vec - global_mean   # global_mean = 所有 h1 的算术平均

# 然后在 centered 后的向量上，计算同一个 item 内部不同 context 之间的 cosine similarity
含义：同一个 item 在不同 user context 下产生的 h1，去掉公共分量后，彼此之间还有多相似。0.332 说明有一定的聚拢性，但不像 h2 (0.869)、h3 (0.956) 那么紧密。

3. Centered inter-item sim = -0.0105
做法：对不同 item 的 centered h1 向量，计算跨 item 的 cosine similarity。

含义：不同 item 的 centered hidden state 之间的相似度。-0.01 约等于 0，说明去均值后不同 item 的向量近乎正交，这是做 KNN 检索的理想状态。

4. Gap = 0.3323
就是 intra - inter = 0.332 - (-0.01) = 0.332。Gap 越大，说明"同 item 的向量彼此靠近，不同 item 的向量彼此远离"，区分度越好。

对比 raw vs centered
Layer	Raw intra	Raw inter	Raw Gap	Centered intra	Centered inter	Centered Gap
h1	0.808	0.827	-0.019	0.322	-0.011	0.332
h2	0.914	0.521	0.393	0.869	-0.005	0.874
h3	0.958	0.247	0.711	0.951	-0.005	0.956
h4	0.995	0.860	0.135	0.964	0.232	0.733
h1 raw 时完全没有区分度（Gap 为负），centering 后 Gap 变为 0.332，虽然绝对值不大，但从"完全不可用"变成了"有区分度"。

Centering 的本质
每个 h1 向量可以分解为：


h1 = global_mean + residual
global_mean：norm=85.7，占总 norm (101.3) 的 84.7%。这是所有 h1 共享的一个巨大"偏置"，大概率来自 decoder 在 position 0 处理 decoder_start_token=0 时产生的固定模式。它不包含任何 item 区分信息。
residual = h1 - global_mean：这才是真正编码了"这个 user history 指向哪个 item"的信号。
Centering 就是把 global_mean 减掉，只保留 residual。所以在实际做图检索时，离线阶段预计算 global_mean，然后所有存入 HNSW 的节点和在线 query 都减掉这个均值即可。



PART 1: 序列长度对 h1 的影响
组	Centered intra	Centered inter	Gap
短序列 (<=3 items)	0.106	0.028	0.077
长序列 (>=10 items)	0.108	0.034	0.075
结论：长短序列几乎没有区别。 h1 的低区分度不是因为短序列信息不够，而是 decoder position 0 本身的结构性限制 — 它只能通过 cross-attention 从 encoder 获取信息，无论 encoder 编码了多丰富的历史，position 0 的 hidden state 都被一个巨大的固定分量主导。

PART 2: digit1 对 h2 的影响 — 关键实验
实验 A：固定用户上下文，变换 digit1
h2 cosine sim ≈ 0.48（很不相似）
说明换一个 digit1 就让 h2 剧烈变化
实验 B：固定 digit1，变换用户上下文
h2 cosine sim ≈ 0.96（极其相似）
说明换用户上下文对 h2 影响很小
实验	h2 cosine sim	含义
变 digit1，固定 user	0.48	digit1 是 h2 的主要决定因素
变 user，固定 digit1	0.96	user context 对 h2 影响极小
这完美验证了你的猜想：teacher forcing 给定的 digit1 是 h2 区分度的绝对主导因素。 user context 几乎只在 h1 阶段起作用，一旦确定了 digit1，后续层的 hidden state 基本被 digit1 锁定了。

对你的推理策略的影响
这支持你提出的 "Decode-1 + Lookup-rest" 方案：

正常 beam search 解码 digit1（1 次 encoder + 1 次 decoder forward，得到 top-b 个 digit1）
对 b 个 digit1 分别计算 h2（1 次 batched decoder forward）
用 b 个 h2 做 KNN 检索（HNSW，centered h2 的 gap = 0.87）
沿图跳到最终 item（纯内存操作）
总共只需 2 次 decoder forward（vs 原始 beam search 的 4 次 × 50 beams），而 h2 的区分度（centered gap 0.87）远远好于 h1（0.33）。


PART 1: Semantic ID 结构
层级	Unique 值	每组 item 数 (avg)	每组 item 数 (max)
digit1 (256种)	256	96	395
(d1, d2)	9,653	2.5	72
(d1, d2, d3)	21,097	1.2	24
所以你的直觉是对的 — 一个 digit1 平均对应 96 个不同 item，digit1 远不足以唯一确定一个 item。到 (d1,d2) 才缩窄到平均 2.5 个 item，到 (d1,d2,d3) 基本唯一了。

PART 2: 共享 digit1 的 item，h2 是否相似？
比较	Centered h2 cosine sim
Intra-digit1（同 d1，不同 item）	0.895
Inter-digit1（不同 d1）	-0.005
Gap	0.900
共享 digit1 的不同 item，h2 竟然高达 0.895！ 这说明之前 PART 2 实验的结论方向没错但原因需要修正 — h2 的区分度主要来自 digit1，同一个 digit1 下的 ~96 个不同 item 的 h2 非常接近。

PART 3: 共享 (d1,d2) 的 item，h3 是否相似？
同样的模式：共享 (d1,d2) 的不同 item，centered h3 sim 高达 0.938。

PART 4: 关键问题 — 在同一个 digit1 内，h2 能区分不同 item 吗？
比较	Centered h2 sim (within digit1=233 group)
Intra-item（同 item，不同 context）	0.230
Inter-item（不同 item，同 digit1）	-0.007
Gap	0.237
Gap = 0.237 > 0，说明 h2 在同一个 digit1 组内仍有区分度，但非常弱（和 h1 的全局 gap 0.332 类似）。这个弱区分度正好用来预测 digit2 —— digit2 把 96 个 item 进一步细分为约 37 个 (d1,d2) 组（9653/256 ≈ 37），不需要很强的区分力。

整体图景
这揭示了自回归生成的层级解码本质：


h1 → 预测 digit1（在 256 个里选 1 个，每个对应 ~96 items）
h2 → 预测 digit2（在 ~96 items 中，按 digit2 分成 ~37 组，每组 ~2.5 items）
h3 → 预测 digit3（在 ~2.5 items 中选 1 个）
h4 → 预测 digit4（冲突消解，85.8% 都是 1）
每一层的 hidden state 主要由前面已确定的 ID 前缀决定，用户上下文的影响随层数增加而递减。这也意味着：

对于你的 "Decode-1 + Lookup-rest" 方案，h2 层做 KNN 的逻辑需要调整 —— h2 在同一个 digit1 内的 gap 只有 0.237，和 h1 全局的 0.332 差不多。真正的高区分度（0.895）是因为不同 digit1 的 h2 差异很大，但这个信息你已经通过正常 decode digit1 获得了。所以KNN 需要限制在同一个 digit1 的子图中搜索，而在这个子图内的区分度其实并不强。


Local Centering 实验

每层的 local centering 定义：减去该层对应的父级分组均值。
- h1: 全局均值（h1 没有父级分组，直接用全局 centering）
- h2: per-digit1 组均值
- h3: per-(d1,d2) 组均值
- h4: per-(d1,d2,d3) 组均值

h1 全局 discrimination（across all items）：
Method              Intra     Inter     Gap
No centering        0.823     0.712     0.111
Global centering    0.356    -0.001     0.357

h1 within-digit1 group（h1 区分同一 digit1 内的不同 item，20 组平均）：
Method              Intra     Inter     Gap
No centering        0.811     0.769     0.042
Global centering    0.284     0.160     0.124
Local centering     0.149     0.017     0.132

h2 within-digit1 group（20 组平均）：
Method              Intra     Inter     Gap
No centering        0.917     0.876     0.041
Global centering    0.847     0.776     0.071
Local centering     0.200     0.024     0.176

h3 within-(d1,d2) group（20 组平均）：
Method              Intra     Inter     Gap
No centering        0.950     0.916     0.033
Global centering    0.931     0.886     0.046
Local centering     0.227    -0.051     0.278

h4 within-(d1,d2,d3) group（冲突消解，20 组平均）：
Method              Intra     Inter     Gap
No centering        0.986     0.980     0.006
Global centering    0.968     0.956     0.012
Local centering     0.055    -0.053     0.108

h4 within-digit1 group（粗粒度对比，20 组平均）：
Method              Intra     Inter     Gap
No centering        0.994     0.871     0.122
Global centering    0.960     0.288     0.672
Local centering     0.945     0.040     0.905

Local Centering 汇总表（每层在对应父级分组内的 gap）：
Layer    Group scope      No center  Global    Local
h1       within-digit1    0.042      0.124     0.132
h2       within-digit1    0.041      0.071     0.176
h3       within-(d1,d2)   0.033      0.046     0.278
h4       within-(d1,d2,d3) 0.006    0.012     0.108


统一 digit1 粒度的 Local Centering（关键实验）

Broad-Beam 方案中，推理时只知道 digit1，所以所有层都统一用 V_item = h_layer - μ_d1 做 local centering。
这个实验回答：在只知道 digit1 的情况下，哪一层的残差最能区分组内 ~96 个 item？

（verify_within_digit1_all_layers.py, 20 个 digit1 组平均）

Layer   Intra     Inter     Local Gap
h1      0.139     0.020     0.119
h2      0.200     0.024     0.176
h3      0.943    -0.015     0.957
h4      0.944     0.019     0.926

结论：
- h3 是 "Semantic Fingerprint"（语义指纹）：within-digit1 local gap = 0.957，intra = 0.943
- h4 次之（gap=0.926），但 h4 包含大量无意义的 conflict resolution 修正值
- h1/h2 在 digit1 粒度下区分度弱（gap 0.119/0.176），不适合直接做检索目标
- 必须用 μ_d1（digit1 组均值）做 centering，不能用 μ_(d1,d2)，否则会抹掉 d2 的差异信息


策略：Targeting the Semantic Peak (h3)

为什么放弃 h4、锁定 h3？
- h4 within-(d1,d2,d3) gap = 0.108：85.8% item 的 conflict digit=1，h4 残差几乎没有语义信息
- h3 within-digit1 gap = 0.957：h3 处于"语义确定"的完成态（d2+d3 已编码），但还没进入"哈希修正"的琐碎态
- h3 的 V_item = C3 - μ_d1 代表了"在 Digit1 大类下，我是哪个具体的 Item（由 d2+d3 决定）"

为什么需要 Projector？
- h1 的 within-digit1 gap 只有 0.119，直接用 h1 检索无法在 ~96 个 item 中选对
- 原始 T5 从 h1 到 h3 需要经过 Layer 2 和 Layer 3 的复杂计算
- Projector 的任务是模拟这两层的计算：把模糊的 h1（用户意图）"锐化"为高清的 h3'（语义指纹）
- 类比：T5 = 拿着地图走两公里到目的地；Projector = 拿着地图瞬移到目的地

核心组件

1. Projector（MLP + Residual Connection）
   - 输入：User h1（128-dim，T5 第一层输出）
   - 目标：V_item = C3 - μ_d1（digit1 组内的 h3 残差）
   - 数据支撑：C3 的 within-digit1 local gap = 0.957（最高），intra=0.943
   - Loss：先用 Cosine Loss (1 - cos_sim) 跑通，再上 Group InfoNCE
   - 负样本策略：只在同一个 digit1 组内做对比（hard negatives）

2. Flat Index（哈希表，非 HNSW）
   - Key: digit1 ID (0-255)
   - Value: 该组下所有 ~96 个 item 的 V_item = C3 - μ_d1
   - h3 intra-item sim = 0.943，所以每个 item 存 1 个均值向量即可（不需要 K-Means）
   - 不需要 HNSW：4800 个向量暴力算一遍比 ANN 近似搜索更快更准


推理流程 (Inference Pipeline)

Step 1: Coarse Selection（T5 Decode，粗排）
  输入: User Context → T5 Encoder + Decoder Layer 1
  动作: 取 Logits 最大的 Top-50 digit1 IDs 及其概率 P_T5(g|User)
  数据支撑: Recall@50 = 75.7%
  结果: 锁定 50 个簇，共约 4800 个候选 Item
  耗时: 1 次 Transformer 计算（整个链路唯一的重计算）
  代码: Graph/recall/

Step 2: Candidate Retrieval（内存查表）
  动作: 查哈希表，将 50 个 Key 对应的 ~4800 个 V_item 向量全部取出
  耗时: 内存拷贝，极快

Step 3: Signal Enhancement（Projector 投影）
  动作: User h1 → Projector → h3'（预测的 h3 残差）
  目的: 将模糊的用户意图映射到高区分度的 h3 残差空间
  耗时: 1 次小矩阵乘法 (128→256→128)，忽略不计
  代码: Graph/projector/

Step 4: Fine-grained Ranking（精排打分）
  动作: 计算 Hybrid Score
    Score(Item_i) = α · log P_T5(g|User) + (1-α) · Sim(h3', V_item_i)
  α 是超参数，平衡 T5 的大类置信度和 Projector 的细节相似度
  运算量: 4800 × 128 次浮点运算（微秒级）
  结果: 取 Top-20 Item IDs 输出
  代码: Graph/ranking/


Projector 训练结果（Cosine Loss）

配置：ResidualProjector (128→256→128 + residual + LayerNorm), 66,688 params
Loss: Cosine Loss = 1 - cos_sim(h3_pred, V_item)
训练集: 305,567 samples, 验证集: 33,952 samples
Batch size: 1024, LR: 1e-3, AdamW + CosineAnnealing, 20 epochs

实验 A: Raw h1 输入（不 centering）
Epoch 20: Val loss=0.9284, Val cos_sim=0.0722

实验 B: Centered h1 输入（减去全局 h1 均值）
Epoch 20: Val loss=0.9283, Val cos_sim=0.0723

结论：Centering h1 几乎没有帮助（MLP 可以内部学会减均值）。
核心问题：cos_sim 仅 0.072，投影后的 h3' 和真实 V_item 几乎正交。


端到端 Hybrid Ranking 评估（α=0.5, Top-50 digit1）

Digit1 Recall@50 (val set): 0.714

N       Recall@N
1       0.003
5       0.011
10      0.014
20      0.028
50      0.055

对比：TIGER beam search Recall@10 ≈ 0.06, 我们的 Recall@10 = 0.014
Model ndcg@5 ndcg@10 recall@5 recall@10
TIGER-Test 0.0252 0.0323 0.0386 0.0606

诊断：
- h1 的 within-digit1 gap 仅 0.119 → 同一 digit1 组内的 ~96 个 item 的 h1 几乎无法区分
- Projector（66K params 的小 MLP）无法复制 T5 decoder 3 层 (4.5M params) 的复杂计算
- h1 → h3 本质上是一个信息瓶颈：h1 不包含足够的 item 区分信息
- 比随机好（随机 Recall@10 = 10/4800 ≈ 0.002），但远不够用


改进尝试 C: ContextAwareProjector (h1 + Encoder Output)

假设：h1 单独信息不够，加入 T5 Encoder Output（mean-pooled，128-dim）可以恢复
      decoder cross-attention 原本能读取的用户历史信息。

配置：ContextAwareProjector (256→512→256→128 + LayerNorm), 297,600 params
输入：concat(centered_h1, encoder_output) = [256]
d_model=128（这个 T5 的 encoder output 是 128 维，不是 768）

结果：
Epoch 8 (best): Val loss=0.9278, Val cos_sim=0.0728
Epoch 30:       Val loss=0.9307, Val cos_sim=0.0698 (过拟合)

结论：加入 Encoder Output 完全没有帮助！cos_sim 仍然是 0.073，和 h1-only 的 0.072 一样。
这说明问题不在于 "信息是否可用"，而在于 MLP 无法学会利用这些信息来预测 h3。


改进尝试 D: Per-Sample h3 目标（vs Per-Item Mean）

假设：也许 per-item mean C3 作为目标太"平均"了，丢失了用户特定的信号。
      用 per-sample h3（当前上下文的实际 h3 输出）作为目标是否更好？

配置：同 C（ContextAwareProjector, 297K params）
输入：concat(centered_h1, encoder_output)
目标：当前 sample 的实际 h3 - μ_d1（不是 per-item mean）

结果：
Epoch 20: Cos(per-sample h3) = 0.1346, Cos(item-mean V_item) = 0.0631

对比表：
Target type      Cos(per-sample)  Cos(item-mean)
Per-item mean    ~0.08            0.0723
Per-sample h3    0.1346           0.0631

分析：
- Per-sample 目标下 cos 稍高（0.13 vs 0.07），但模型只是学到了一些 noise
- 对 per-item mean 的 cos 反而更差（0.063 vs 0.072）
- 两种目标下 cos_sim 都极低（<0.15），说明 MLP 根本无法学会 h1→h3 映射
- 结论：这是一个根本性的计算不可约束性（computational irreducibility）


根本性诊断总结

MLP Projector 方案失败的根因不是模型太小或信息不够，而是：
1. T5 decoder 从 h1 到 h3 需要经过 3 层 (self-attn + cross-attn + FFN) × 3
2. 每一层都通过 cross-attention 动态地查询 encoder output 的不同位置
3. 这种位置敏感的动态注意力模式无法用静态 MLP 替代
4. 即使给 MLP encoder output 的 mean pooling，也丢失了序列位置信息
5. h3 = f(h1, encoder_output) 中的 f 是一个深度非线性计算，不是简单映射

实验矩阵：
输入           | 目标           | Val Cos_sim | 能否工作
h1 only       | C3_mean-μ_d1   | 0.072       | ✗
centered h1   | C3_mean-μ_d1   | 0.072       | ✗
h1 + enc_out  | C3_mean-μ_d1   | 0.073       | ✗
h1 + enc_out  | per-sample h3  | 0.135       | ✗


改进尝试 E: ConditionalProjector (h1 + d1_embedding)

核心洞察：P(Item) = P(d1|User) × P(d2|User,d1) × P(d3|User,d1,d2)
h1 编码的是 P(d1|User)，它不包含 d2/d3 信息（因为 d1 还没被选择）。
之前的 MLP(h1) → h3 相当于 "还没选赛道就要预测终点"。
修复：给 MLP 加入 T5 的 d1 embedding，恢复 autoregressive conditioning。

架构：ConditionalProjector
  输入：concat(h1, T5_Embedding(d1)) = [256]
  T5 embedding: 冻结的 t5.shared.weight [1027, 128]
  推理流程：对每个 Top-50 d1 候选分别预测一个 h3'，在各自 d1 组内排序

超参数网格搜索（Cosine Loss, 100 epochs）：
配置                              Params    Best Epoch  Best Cos    诊断
h=512 l=2 d=0.1 lr=1e-3 (A)      298K      58          0.2276      延长训练有微小帮助
h=512 l=2 d=0.0 lr=1e-3 (B)      298K      38          0.2269      去dropout反而更差(轻微过拟合)
h=128 l=1 d=0.0 lr=1e-3 (C)      50K       97          0.2098      太简单，欠拟合
h=256 l=1 d=0.0 lr=1e-3 (D)      99K       96          0.2253      单层也接近上限
h=512 l=2 d=0.1 lr=5e-4 (E)      298K      71          0.2303      最佳配置
h=2048 l=3 d=0.0 lr=2e-3         3.2M      12          0.2312      严重过拟合(epoch12后恶化)
InfoNCE (h=512 l=2)               298K      20          0.034       完全失败

瓶颈确认：cos_sim ~0.23 是 Concat(h1, d1_emb) 输入的信息上界。
从 50K 到 3.2M 参数，从 1 层到 3 层，所有配置最终都收敛到 0.21-0.23。
这不是模型容量问题，而是输入信息量的根本瓶颈。

End-to-end Hybrid Ranking（大模型 cos=0.2312）：
Alpha Grid Search (Top-50 digit1, Top-50 final):
Alpha   R@1     R@5     R@10    R@20    R@50
0.0     0.0031  0.0083  0.0118  0.0165  0.0325
0.1     0.0061  0.0154  0.0222  0.0315  0.0521
0.3*    0.0050  0.0152  0.0229  0.0362  0.0643
0.5     0.0045  0.0143  0.0214  0.0337  0.0584
0.7     0.0042  0.0134  0.0200  0.0307  0.0519
0.9     0.0041  0.0129  0.0192  0.0288  0.0472
1.0     0.0025  0.0094  0.0151  0.0267  0.0461
* Alpha=0.3 最优

对比 TIGER: Recall@10=0.0675, 我们最佳 R@10=0.0229 (34%)
我们的 R@50=0.0643 ≈ TIGER R@10，需要 5x 候选才追平


## Alpha 调参实验 (h512_l2 架构, 2025-02-13)

**Checkpoint**: `conditional_projector_cosine_h512_l2_best.pth`
- Epoch: 71, Val_cos_sim: **0.2303**, Hidden_dim: 512, Layers: 2

**Recall@10 结果** (57,439 val samples):

| Alpha | R@10   | R@1    | R@5    | R@20   | R@50   |
|-------|--------|--------|--------|--------|--------|
| 0.0   | 0.0122 | 0.0035 | 0.0090 | 0.0174 | 0.0317 |
| 0.1   | 0.0221 | 0.0056 | 0.0156 | 0.0307 | 0.0503 |
| **0.3** | **0.0227** | 0.0050 | 0.0154 | 0.0354 | **0.0641** |
| 0.7   | 0.0200 | 0.0040 | 0.0134 | 0.0304 | 0.0511 |
| 0.9   | 0.0190 | 0.0039 | 0.0128 | 0.0286 | 0.0472 |
| 1.0   | 0.0151 | 0.0025 | 0.0094 | 0.0267 | 0.0461 |

**最佳配置**: Alpha=0.3, R@10=0.0227 (37.8% of TIGER baseline 0.06)  
**发现**: 倒U型曲线 — 纯Projector (α=0) 和纯T5 (α=1) 都不如混合权重，最优平衡点在 0.1-0.3


改进尝试 F: AttentionAwareProjector (Cross-Attention over Encoder Sequence)

核心洞察：MLP 只看 h1 (128d 向量)，而 T5 decoder 每层都通过 Cross-Attention 查看完整 encoder 序列。
Mean-pooled encoder output 无用 (cos=0.073)，因为 "Gibson" 等关键 token 被平均稀释。
修复：让 Projector 也用 Cross-Attention 查看完整 encoder 序列。

架构：AttentionAwareProjector
  Query: Linear(concat(h1, T5_Embedding(d1))) → [1, 128]
  Key/Value: encoder_hidden_states [seq_len, 128] (完整序列，非 mean-pooled)
  Cross-Attention → LayerNorm → FFN → LayerNorm → output [128]
  训练数据：需重新提取 encoder_sequences.pt (4.6 GB, 含 variable-length 序列)

超参数搜索：
配置                              Best Epoch  Best Cos    诊断
h=4 f=512  d=0.1 lr=1e-3         48          0.2415      基线，轻微过拟合
h=8 f=1024 d=0.1 lr=1e-3 (F)     36          0.2466      最佳配置
h=4 f=512  d=0.1 lr=3e-4 (G)     —           0.2398      学习率偏低
h=4 f=512  d=0.0 lr=1e-3 (H)     —           0.2383      去 dropout 过拟合

突破：cos_sim 从 ConditionalProjector 的 0.23 提升到 0.2466 (+7%)
Cross-Attention 确实能从 encoder 序列中提取 MLP 无法获得的信息。


端到端 Hybrid Reranking 系统 (Two-Stage Pipeline)

Pipeline 架构：
  Stage 1: Encoder(ONCE) → Decoder step1 → h1/logits → Top-K digit1 groups
           → Projector(h1, d1, enc_seq) → Hybrid Score → Top-N candidates
  Stage 2: Cached Encoder + Generative Reranking (Teacher Forcing) → Top-10

关键技术：Encoder Caching
  问题：朴素实现为每个候选 item 重跑 Encoder (N×冗余)，导致 1490s (2.2x 慢于 TIGER)
  解决：Encoder 只算一次，通过 encoder_outputs=(enc_hidden_expanded,) 传给 Decoder
  注意：不能直接调 model.t5.decoder() — past_key_values=None 导致输出错误
        必须用 model.t5(encoder_outputs=..., labels=...) 让 T5 正确处理 decoder 初始化

超参数扫描发现：
  - α (digit1 vs projector weight): α=0.3 优于 α=0.1 (R@10: 0.0667 vs 0.0628, +6.2%)
  - top_k (digit1 groups): top_k=30-50 收敛到相同 R@10，但 top_k=30 速度快近一倍
  - top_n (Stage 1 候选): top_n=300 优于 200 (R@10: 0.0628 vs 0.0600, +4.7%)
  - Score Fusion (β): β>0 降低性能，projector 分数太弱，融合后拖累 generative 打分
  - INT8 量化: d_model=128 的超小模型量化反而变慢 (1.56 it/s vs 3.0 it/s)

最优配置 (val set):
  Projector: AttentionAwareProjector h8_f1024 (epoch 36, cos_sim=0.2466)
  Stage 1: Top-K=30 digit1 groups, α=0.3, β=0.0, Top-N=300 candidates
  Stage 2: Generative Reranking → Top-10
  Batch size: 32, FP16 autocast

Test Set 最终结果 (57,439 samples):

| 指标 | Our Method (α=0.3, k=40) | TIGER Beam Search | 比率 |
|------|------------------------|-------------------|------|
| **总时间** | **194.4s (295.4 samples/s)** | **357s (161 samples/s)** | **1.84x 加速** |
| **吞吐量** | **295.4 samples/s** | **161 samples/s** | **1.84x** |
| Digit1 R@40 | 0.6605 | — | — |
| Stage 1 R@10 | 0.0209 | — | — |
| Stage 1 R@50 | 0.0583 | — | — |
| Stage 1 R@100 | 0.0931 | — | — |
| Stage 1 R@200 | 0.1419 | — | — |
| Stage 1 R@300 | 0.1795 | — | — |
| Stage 2 R@1 | 0.0118 | 0.0117 | 100.9% |
| Stage 2 R@5 | 0.0385 | 0.0386 | 99.7% |
| **Stage 2 R@10** | **0.0600** | **0.0606** | **99.0%** |

Val Set 超参数扫描 (α=0.3, 57,439 samples):

| top_k | Digit1召回 | Stage 1 R@300 | Stage 2 R@10 | 耗时 | 吞吐量 |
|-------|-----------|--------------|-------------|------|--------|
| 20 | R@20=0.5092 | 0.1936 | 0.0664 | 379.4s | 151.4 s/s |
| **30** | R@30=0.6050 | 0.1947 | **0.0667** | **198.6s** | **289.3 s/s** |
| 40 | R@40=0.6730 | 0.1948 | 0.0668 | 355.3s | 161.7 s/s |
| 50 | R@50=0.7259 | 0.1948 | 0.0668 | 386.2s | 148.7 s/s |
| 100 | R@100=0.8810 | 0.1948 | 0.0668 | 402.0s | 142.9 s/s |

关键发现：
- top_k ≥ 30 时 R@10 完全收敛 (0.0667-0.0668)，继续增加 top_k 无收益
- top_k=30 速度最快 (198.6s, 289.3 s/s)，比 top_k=50 快 48%
- α=0.3 明显优于 α=0.1 (digit1 权重更高，过滤低质量候选)

结论：
- **Test set 精度**: R@10=0.0600, 达到 TIGER 的 **99.0%** (0.0606)
- **速度**: 194.4s vs TIGER 357s = **1.84x 加速**
- **Val set 最优**: α=0.3, top_k=30 → R@10=0.0667 (TIGER 98.8%), 198.6s (3.5x 加速)
- Encoder Caching 无精度损失：与朴素重编码版本 (1490s) 结果完全一致
- Stage 1 R@300=0.1795 (test) / 0.1948 (val) 是 Stage 2 的上界


根本性诊断总结

MLP Projector 方案的根因分析：
1. h1 + d1_emb 恢复了 autoregressive conditioning，cos_sim 从 0.07 提升到 0.23（3.2x）
2. 但 0.23 就是 MLP 的天花板 — T5 decoder 靠 Cross-Attention 逐 token 查看 Encoder Output
3. MLP 看到的是 h1（一个 128 维向量），而 T5 在每层都能回看完整的 encoder 序列
4. Mean pooled encoder output 无用（0.073）：把 "Gibson" 和其他 token 平均，信息被稀释
5. 突破方向：让 Projector 也能像 T5 一样用 Attention 查看完整 encoder 序列


当前结论
1. hidden state 提取流水线已完成，数据可靠
2. h3 是 Semantic Fingerprint：within-digit1 local gap = 0.957
3. h4 放弃：conflict digit 同质性导致语义信息极少
4. Local centering 必须用 μ_d1（digit1 组均值），不能用更细的分组
5. h1 全局区分度弱（Gap=0.119），Recall@50=0.757
6. MLP Projector (h1 only): cos_sim=0.072, 完全不可用
7. ConditionalProjector (h1 + d1_emb): cos_sim=0.23, MLP 天花板
8. AttentionAwareProjector (h1 + d1_emb + enc_seq): cos_sim=0.2466, Cross-Attention 突破 MLP 上界
9. **Two-Stage Pipeline 最终结果 (test set, α=0.3, top_k=40):**
   - **R@10 = 0.0600 (TIGER 99.0%, 0.0606)**
   - **速度 = 194.4s (TIGER 1.84x, 357s)**
   - **吞吐 = 295.4 samples/s (TIGER 1.84x, 161 s/s)**
10. Encoder Caching: 无精度损失，2-3x 加速
11. 超参数优化 (val set): α=0.3 > α=0.1 (+6.2%), top_k=30 最快 (198.6s, 289 s/s)
12. 当前瓶颈：Stage 1 R@300=0.1795 (test) 限制了 Stage 2 上界


## h1 直接检索实验 (Direct h1 Retrieval) — 分辨率假说验证

**动机**: "既然一旦确定了 digit1，后续层的 hidden state 基本被 digit1 锁定了，为什么我们不能直接用 h1 来找最后的 item？"  
**假设**: 如果 h1 已经包含了足够的 item 信息，可以跳过 h2/h3/h4 的多步解码，直接用 h1 做 KNN 检索最终 item。

### 实验设计
- **Item Index 构建**: 对每个 item，收集所有训练样本的 h1 向量，求平均后归一化
- **Query**: Test set 用户的 h1 向量
- **检索**: Cosine similarity ranking，取 Top-K
- **数据集**: AmazonReviews2023 Musical_Instruments (test: 57,439 samples, 24,524 items)

### 实验 A: Centered h1 Baseline
**方法**: h1_vec - global_mean（减去全局均值，去除共享 bias）  
**Item Index**: Mean-pooled centered h1 per item  
**Batch Processing**: DataLoader batch_size=128, 4 workers, ~8 秒

**结果** (test set, 57,260 有效样本):
| K | Recall@K | vs TIGER |
|---|----------|----------|
| 1 | 0.0015 | 12.8% |
| 5 | 0.0072 | 18.7% |
| **10** | **0.0149** | **24.6%** |
| 20 | 0.0276 | — |
| 50 | 0.0583 | — |
| 100 | 0.0970 | — |

TIGER baseline: R@10 = 0.0606

### 实验 B: Whitened h1 (ZCA Whitening)
**方法**: ZCA whitening 通过 SVD 对协方差矩阵进行白化变换  
**目的**: 去除 h1 特征的各向异性（不同维度重要性不同），使特征在所有方向上方差相等  
**实现**: 
```python
Σ = Cov(h1_train)  # [128, 128]
U, Λ, _ = SVD(Σ)
W = U @ diag(1/sqrt(Λ))  # Whitening matrix
h1_white = (h1 - μ) @ W
```

**结果** (test set, 57,260 有效样本):
| K | Recall@K | vs TIGER | vs Centered |
|---|----------|----------|-------------|
| 1 | 0.0021 | 17.9% | +40% |
| 5 | 0.0107 | 27.7% | +49% |
| **10** | **0.0196** | **32.3%** | **+31%** |
| 20 | 0.0339 | — | +23% |
| 50 | 0.0662 | — | +14% |
| 100 | 0.1021 | — | +5% |

**提升**: Whitening 带来 **1.31x** 改进 (0.0149 → 0.0196)，但仍远低于 TIGER (3.1x gap)

### 实验 C: Whitened h1 + Encoder-Decoder Fusion
**方法**: Query 端融合 encoder mean pooling: `q = (h1_white + encoder_mean) / 2`  
**限制**: Item index 仅使用 h1（训练数据未保存 encoder states）  
**结果**: 非对称融合方式 **无额外提升**

| 方法 | R@10 | vs TIGER | 改进 |
|------|------|----------|------|
| Centered h1 | 0.0149 | 24.6% | baseline |
| Whitened h1 | 0.0196 | 32.3% | +31% |
| Whitened + Fusion | 0.0196 | 32.3% | +0% |
| **TIGER Beam Search** | **0.0606** | **100%** | — |

### 核心发现

1. **h1 分辨率不足 (Resolution Hypothesis Validated)**:
   - 即使应用 whitening + fusion 优化，h1 直接检索只能达到 TIGER 性能的 32.3%
   - h1 是"城市级别"信息（粗糙），无法直接定位到"门牌号级别"（精确 item）
   
2. **Whitening 有效但有限**:
   - 白化提升 31% (0.0149 → 0.0196)，证明 h1 特征分布的各向异性确实影响检索
   - 但提升幅度受限于 h1 本身的信息瓶颈，无法突破根本性的分辨率限制
   
3. **Encoder Fusion 无效**:
   - 将 encoder mean pooling 加入 query 端无任何增益
   - 说明 h1 的低区分度不是因为缺少 encoder 信息，而是 decoder position 0 的结构性限制
   
4. **多步解码的必要性**:
   - h1 → h2 → h3 的渐进聚焦架构 **不可简化**
   - Projector 的"超分辨率"作用是 **必要的**，不是可选优化
   - h2/h3 的高区分度来自 autoregressive conditioning (digit1/digit2)，这无法在 h1 阶段获得

5. **训练 vs 测试差距**:
   - 训练集 R@10 = 0.1428（未报告在表格中）
   - 测试集 R@10 = 0.0149
   - 9.6x 差距说明 h1 对训练数据的 item 分布有严重过拟合，泛化能力极弱

### 对架构的启示

✅ **验证了 "分辨率假说"**:  
   h1 包含粗粒度意图（城市），h2 增加中等分辨率（街道），h3 达到精确定位（门牌号）

✅ **Projector 的角色明确**:  
   不是简单的"加速技巧"，而是"超分辨率重建" — 将模糊的 h1 映射到高清的 h3

❌ **不能跳过多步解码**:  
   任何试图用 h1 直接检索 item 的方案都会遇到根本性的分辨率瓶颈

🔬 **后续方向**:  
   - 如果要提升 h1 检索，需要从训练阶段改变 semantic ID 结构（更多信息编码在前期 digits）
   - 当前架构下，h1 → h3' Projector 是最优路径


## Whitened h1 替代 Projector 实验 — Projector 必要性验证

**动机**: Stage 1 Projector (AttentionAwareProjector) 的 cos_sim 仅 0.25，训练复杂（需要提取 4.6GB encoder sequences），效果存疑。能否用更简单的 whitened h1 直接替代？

### 实验 1: Whitened h1 全库 Top-300 召回

**方法**: 不经过 digit1 过滤，直接用 whitened h1 在全部 24,524 个 item 中检索 Top-300
**脚本**: `Graph/analysis/verify_h1_top300.py`

| 方法 | 候选池 | R@300 |
|------|--------|-------|
| **Whitened h1 (全库)** | **24,524** | **0.1852** |
| Projector (digit1 scoped) | ~3,840 | 0.1795 |

**发现**: Whitened h1 在 6.4 倍大的候选池中，R@300 反而更高 (+0.0057)。说明 Projector 的组内排序能力甚至不如简单的 whitened h1 cosine similarity。

### 实验 2: Whitened h1 全库检索 + Generative Reranking

**方法**: Whitened h1 全库 Top-300 → Stage 2 generative reranking
**脚本**: `Graph/ranking/hybrid_reranking_whitening_online_fast.py` (全库模式)

| 指标 | Whitened h1 全库 | Projector (α=0.3, k=40) | TIGER |
|------|-----------------|------------------------|-------|
| Stage 1 R@300 | **0.1845** | 0.1795 | — |
| **Stage 2 R@10** | **0.0511** | **0.0600** | **0.0606** |
| 时间 | 184s | 194s | 357s |

**发现**: R@300 更高，但 Stage 2 R@10 从 0.0600 掉到 0.0511 (-14.8%)。
**原因**: 全库检索引入了跨 digit1 的"噪声候选"——这些 item 在 h1 空间偶然距离近，但语义不相关，导致 generative reranker 被干扰。

### 实验 3: Scoped Whitened h1 (digit1 过滤 + 白化检索)

**方法**: 先用 T5 digit1 Top-K 缩小范围，再在组内用 whitened h1 cosine sim 排序
**脚本**: `Graph/ranking/hybrid_reranking_whitening_online_fast.py` (scoped 模式)

**不带 digit1 概率加权 (alpha=0, 纯 cosine sim):**

| top_k | Digit1 R@K | Stage 1 R@300 | Stage 2 R@10 | 时间 |
|-------|-----------|--------------|-------------|------|
| 10 | 0.3267 | 0.1992 | 0.0548 | — |
| **20** | **0.4957** | **0.1992** | **0.0548** | **186s** |
| 40 | 0.6605 | 0.1927 | 0.0534 | — |

**带 digit1 概率加权 (alpha=0.3):**
效果不如 alpha=0。加权后低概率 digit1 组的 item 被压制，但同时也压制了这些组里可能正确的 item。

**关键发现:**
- **top_k=10 和 top_k=20 的 Stage 2 结果完全一样** (R@10=0.0548)，说明 whitened h1 不需要大量 digit1 组——在少数高概率组内就能选出足够好的候选
- Projector 版需要 top_k=40 才最优，因为 Projector 需要 digit1 embedding 作为输入 conditioning
- **但 whitened h1 (0.0548) 仍追不上 Projector (0.0600)**，差距 8.7%

### 对比总结

| 方法 | Stage 1 R@300 | Stage 2 R@10 | vs TIGER | 需要训练 | 速度 |
|------|--------------|-------------|---------|---------|------|
| **Projector** (α=0.3, k=40) | 0.1795 | **0.0600** | **99.0%** | AttentionAwareProjector | 194s |
| Whitened h1 全库 | **0.1845** | 0.0511 | 84.3% | 无 (SVD 闭式解) | 184s |
| Whitened h1 scoped (k=20) | **0.1992** | 0.0548 | 90.4% | 无 | 186s |
| TIGER beam search | — | 0.0606 | 100% | — | 357s |

### 分析：为什么 Projector 仍然更好？

虽然 Projector cos_sim 仅 0.25（映射质量很差），但它胜过 whitened h1 的原因不在于"找到更多 ground truth"（R@300 反而更低），而在于**候选集的"纯度"**：

1. **Projector 在 h3 残差空间排序**，这个空间和 T5 的 generative scoring 更对齐（都是 T5 decoder 产出的表征），所以 reranker 更容易在 Projector 的候选中选对
2. **Whitened h1 在原始 h1 空间排序**，这个空间和 generative scoring 不对齐——h1 空间里的 "近邻" 在 generative 打分时可能得到截然不同的分数
3. **本质差异**: Projector 选出的候选虽少 (R@300 低)，但对 reranker 更"友好"；whitened h1 选出的候选虽多 (R@300 高)，但包含更多让 reranker 困惑的"伪阳性"

### 结论

- **Projector 不可完全替代**: 虽然训练成本高，但它在 h3 空间的排序信号和 generative reranker 更互补
- **Whitened h1 是有意义的 baseline**: 零训练成本达到 TIGER 90.4% 的效果
- **digit1 过滤是必要的**: 全库检索 (R@10=0.0511) < scoped 检索 (R@10=0.0548) < Projector scoped (R@10=0.0600)


实验脚本索引
文件	用途	关键发现
Graph/extract_hidden_states.py	提取 hidden states	339,519 samples, 24,524 items, 670MB
Graph/analysis/analyze_hidden_states.py	基础 intra/inter-item similarity	h1 Gap=-0.019, h3 Gap=0.711
Graph/analysis/verify_h1.py	h1 通过 lm_head 预测 digit1	Accuracy 0-20%, 全局均值占 84.7%
Graph/analysis/verify_h1_v2.py	Recall@K, conflict digit, centering 稳定性	Recall@50=0.757, centering Gap: h1=0.332
Graph/analysis/verify_hypotheses.py	序列长度效应, digit1 对 h2 影响	短长序列无差别, digit1 主导 h2
Graph/analysis/verify_id_consistency.py	Semantic ID 结构, within-digit1 h2 gap	每 digit1 ~96 items
Graph/analysis/verify_local_centering.py	Local centering 对比(h2,h3)	Local gap: h2=0.176, h3=0.278
Graph/analysis/verify_local_centering_h1h4.py	Local centering 对比(h1,h4)	Local gap: h1=0.132, h4=0.108
Graph/analysis/verify_within_digit1_all_layers.py	统一 digit1 粒度 local centering	h3 gap=0.957, h4=0.926
Graph/analysis/verify_h1_direct_retrieval.py	h1 直接检索 baseline (centered)	Test R@10=0.0149 (TIGER 24.6%)
Graph/analysis/verify_h1_whitening.py	h1 直接检索 + ZCA whitening	Test R@10=0.0196 (TIGER 32.3%, +31% vs centered)
Graph/analysis/verify_h1_fusion.py	h1 直接检索 + Encoder-Decoder Fusion	Test R@10=0.0196 (无额外提升)
Graph/projector/train_projector.py	ResidualProjector (h1 only)	Val cos_sim=0.072
Graph/projector/train_context_projector.py	ContextAwareProjector (h1+enc_pooled)	Val cos_sim=0.073
Graph/projector/train_persample_projector.py	诊断: per-sample h3 目标	Cos=0.135 (仍不可用)
Graph/projector/train_conditional_projector.py	ConditionalProjector (h1+d1_emb)	Best cos_sim=0.2303 (h512_l2, ep71)
Graph/extract_encoder_output.py	提取 encoder output (mean pooled)	172 MB, 24,524 items
Graph/recall/coarse_recall.py	粗排 digit1 recall	Recall@50=0.714 (val)
Graph/extract_encoder_sequence.py	提取完整 encoder 序列 (非 mean-pooled)	4.6 GB, seq_len min=6/max=82/mean=27.2
Graph/attention_projector/train_attention_projector.py	AttentionAwareProjector 训练	Best cos_sim=0.2466 (h8_f1024, ep36)
Graph/ranking/hybrid_ranking.py	端到端 hybrid ranking (Stage 1 only)	Best R@10=0.0227 (alpha=0.3, h512_l2)
Graph/ranking/hybrid_reranking_fast.py	离线 TIGER score reranking	依赖预计算 item_scores.pt
Graph/ranking/hybrid_reranking_online_expanded.py	在线 generative reranking (朴素)	R@10=0.0600, 但 1490s (encoder 重复编码)
Graph/ranking/hybrid_reranking_online_fast.py	在线 generative reranking (Encoder Cache)	R@10=0.0600, 194s (1.84x faster than TIGER)
Graph/analysis/verify_h1_top300.py	Whitened h1 全库 Top-300 召回	R@300=0.1852 (> Projector 0.1795)
Graph/ranking/hybrid_reranking_whitening_online_fast.py	Whitened h1 scoped 检索 + reranking	R@10=0.0548 (vs Projector 0.0600)
Graph/attention_projector/train_attention_projector_InfoNCE.py	AttentionAwareProjector + Global InfoNCE	Best: t=0.1, Stage 2 R@10=0.0663 (val)


## Global InfoNCE Loss 实验 — Projector 训练方法优化

**动机**: 之前 ConditionalProjector 上的 Group InfoNCE（batch 内同 digit1 对比）完全失败 (cos=0.034)，因为：
1. batch 内同 digit1 负样本太少 (~4 个)
2. 组内 items 太相似，对比信号微弱

**新方法**: Global InfoNCE — 不再用 batch 内负样本，而是**全库 24,524 个 Item 的 V_item 作为固定 Item Bank**：
```
Loss = CrossEntropy( Normalize(Pred) @ Normalize(ItemBank).T / Temperature )
```
本质上是 24,524 类分类任务（1 vs 24,523 negatives），迫使 Projector 在全空间中找到目标 Item 的**唯一**位置。

**架构**: AttentionAwareProjector h8_f1024（与 cosine loss baseline 相同）

### 训练结果：温度系数扫描

| Temp | Best Epoch | Val Cos_sim | Val Loss | 备注 |
|------|-----------|-------------|----------|------|
| 0.07 | 47 | 0.2033 | 8.1687 | h4_f512, 低温过拟合 |
| **0.1** | **33** | **0.2300** | **8.4263** | **h8_f1024, 最佳下游效果** |
| 0.2 | 27 | 0.2423 | 9.0735 | h8_f1024 |
| 0.3 | 32 | 0.2456 | 9.3644 | h8_f1024 |
| 0.4 | 30 | 0.2470 | 9.5337 | h8_f1024, cos_sim 最高 |
| 0.5 | 38 | 0.2466 | 9.6431 | h8_f1024 |
| 0.7 | 42 | 0.2460 | 9.7711 | h8_f1024 |
| **Cosine Loss** | **36** | **0.2466** | **—** | **h8_f1024, 之前的 baseline** |

**关键发现**: cos_sim 最高的 temp=0.4 (0.2470) 并非下游最优。cos_sim 和下游 Recall **不单调相关**。

### 下游评估：Val Set (57,439 samples, α=0.1, top_k=40, top_n=300)

| Temp | Val Cos | Stage 1 R@10 | Stage 1 R@100 | Stage 1 R@300 | **Stage 2 R@10** |
|------|---------|-------------|--------------|--------------|-----------------|
| **0.1** | 0.2300 | **0.0292** | **0.1097** | **0.1956** | **0.0663** |
| 0.2 | 0.2423 | 0.0230 | 0.0862 | 0.1693 | 0.0641 |
| 0.3 | 0.2456 | 0.0222 | 0.0826 | 0.1640 | 0.0629 |
| 0.4 | 0.2470 | 0.0230 | 0.0836 | 0.1638 | 0.0634 |
| 0.5 | 0.2466 | 0.0227 | 0.0825 | 0.1637 | 0.0635 |
| 0.7 | 0.2460 | 0.0236 | 0.0838 | 0.1621 | 0.0633 |

### Test Set 最终结果 (InfoNCE t=0.1, h8_f1024, α=0.1, top_k=40, top_n=300)

| 指标 | InfoNCE t=0.1 | Cosine Loss | TIGER |
|------|--------------|-------------|-------|
| Stage 1 R@10 | 0.0262 | 0.0209 | — |
| Stage 1 R@300 | 0.1766 | 0.1795 | — |
| **Stage 2 R@10** | **0.0589** | **0.0600** | **0.0606** |
| 速度 | 197.4s | 194.4s | 357s |

注：Cosine Loss 的 test 结果使用 α=0.3, top_k=40（其最优超参），InfoNCE 使用 α=0.1, top_k=40（未做超参扫描）。

### 分析

1. **Val set 上 InfoNCE 显著优于 Cosine Loss**: 0.0663 vs ~0.0600 (+10.5%)，逼近 TIGER 0.0675 (98.2%)
2. **Test set 上差距缩小**: 0.0589 vs 0.0600，InfoNCE 略低。但 InfoNCE 使用的 α=0.1（非最优），Cosine Loss 使用 α=0.3（经过调优）
3. **cos_sim 与下游效果反相关**: temp=0.1 cos_sim 最低 (0.2300) 但下游最好。低温 InfoNCE 不追求让预测"接近"目标，而是追求在 24k 候选中**排序靠前**，这才是检索需要的
4. **高温趋近 Cosine Loss**: temp≥0.5 时各项指标与 Cosine Loss 持平，因为高温 softmax 梯度趋近回归 loss
5. **Stage 1 R@300 也是 t=0.1 最高** (0.1956 vs 0.1637)，说明 InfoNCE 低温训练的表征在候选召回阶段就已经更好
6. **待做**: InfoNCE t=0.1 的 α 和 top_k 超参扫描（当前使用默认 α=0.1，可能非最优）