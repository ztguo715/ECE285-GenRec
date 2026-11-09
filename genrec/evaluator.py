
import torch
import torch.nn.functional as F

import sys  # <--- 在这里添加
from collections import defaultdict, OrderedDict

# >>> 新增：工具函数（若已有同名实现可跳过）
def _safe_softmax(logits, dim=-1):
    return F.softmax(logits.float(), dim=dim)

def _entropy_from_probs(p, dim=-1, eps=1e-12):
    p = p.clamp(min=eps)
    return - (p * p.log()).sum(dim=dim)

class Evaluator:
    def __init__(self, config, tokenizer):
        self.config = config
        self.tokenizer = tokenizer

        # 【修改】在指标函数字典中，增加我们新的指标
        self.metric2func = {
            'recall': self.recall_at_k,
            'ndcg': self.ndcg_at_k,
            'recall_c1': self.recall_at_k_for_c1,  # 新增的指标名和对应的函数
            """【confidence 修改 8.4】"""
            # 再添加新指标的占位符，实际计算在 calculate_metrics 中统一处理
            'msp_layer': self.placeholder_metric,
            'ndcg_layer': self.placeholder_metric,
            'self_certainty_rank': self.placeholder_metric,  # 可选
            'self_certainty_pi': self.placeholder_metric  # 可选（调试）
        }
        # 获取Semantic ID的层数（仅TIGER有此属性）
        self.n_digit = getattr(tokenizer, 'n_digit', None)
        """新增结束"""

        self.eos_token = self.tokenizer.eos_token
        self.maxk = max(config['topk'])

    """【confidence 修改 8.4】"""
    # 定义一个占位符函数，因为新指标的计算是逐层的，不适合单一函数签名
    def placeholder_metric(self, *args, **kwargs):
        # 这个函数实际上不会被直接调用
        return 0.0

    """
    “置信度家族”横评
    """
    # 1.逐层 MSP 确保返回 [B,K] 而不是只取 top-1
    def calculate_msp_per_layer(self, eval_data):
        """
        MSP 的语义：它只看“下一步 token 的最可行选项有多确定”，是局部一步的自信。要衡量整条序列，更适合前缀级指标（Self-Certainty(KL 前缀分布)、E-AggSeq/Span、或 MSP 的前缀聚合）。
        返回形如（逐层、逐 beam 的置信度）：
            {
              'msp_layer@1': Tensor[B,K],
              'msp_layer@2': Tensor[B,K],
              ...
            }
        •	Accuracy（同层）：ndcg_token_per_beam@1_i（0/1）
            → ECE_token@i
	    •	Accuracy（最终）：match@1（0/1）
            → WQD_final@i
        """
        out = {}
        for layer_idx, layer in enumerate(eval_data, 1): # 	layer 是一个 dict，包含该层的 all_beam_logits 等
            probs = _safe_softmax(layer['all_beam_logits'], dim=-1)  # [B样本数,K beam数,V] 第 layer_idx 层、每个样本的每条 beam、对该层可选 token 的softmax打分
            msp, _ = probs.max(dim=-1)  # [B,K] 对每个样本的每条 beam，找到概率最大的那个 token 的概率
            out[f'msp_layer@{layer_idx}'] = msp.cpu()  # 把这个 [B, K] 的 MSP 矩阵放到字典里，键名带层号
        return out

    # 2.逐层 neg_perplexity（简化版）
    def calculate_neg_perplexity_per_layer(self, eval_data):
        """
        •	Accuracy（同层）：ndcg_token_per_beam@1_i（0/1）
            → ECE_token@i
        •	Accuracy（最终）：match@1
            → WQD_final@i
        """
        out = {}
        for layer_idx, layer in enumerate(eval_data, 1):
            probs = _safe_softmax(layer['all_beam_logits'], dim=-1)  # [B,K,V]
            logp = (probs.clamp(min=1e-12)).log().max(dim=-1).values  # [B,K]
            out[f'neg_perplexity@{layer_idx}'] = logp.cpu()
        return out


    # 3.逐层 neg_entropy
    def calculate_neg_entropy_per_layer(self, eval_data):
        """
        •	Accuracy（同层）：ndcg_token_per_beam@1_i（0/1）
            → ECE_token@i
	    •	Accuracy（最终）：match@1
            → WQD_final@i
        """
        out = {}
        for layer_idx, layer in enumerate(eval_data, 1):
            probs = _safe_softmax(layer['all_beam_logits'], dim=-1)  # [B,K,V]
            ent = _entropy_from_probs(probs, dim=-1)  # [B,K]
            out[f'neg_entropy@{layer_idx}'] = (-ent).cpu()
        return out

    # 4. 前缀粒度 neg_entropy_prefix_per_layer
    def calculate_neg_entropy_prefix_per_layer(self, eval_data):
        """
        参考 self_certainty_kl 的逻辑，计算前缀（beam）分布的负熵。
        一个高的“前缀负熵”意味着模型对少数几条beam路径非常确定（分布很集中）。
        一个低的“前缀负熵”意味着模型觉得多条beam路径都差不多好（分布很分散）。

        输出与 self_certainty_kl 类似，是逐样本的分数，为了对齐而扩展到 [B, K]。
        """
        out = {}
        T = float(self.config.get('self_certainty_T', 1.0))  # 使用与self-certainty相同的温度系数
        eps = 1e-12

        for layer_idx, layer in enumerate(eval_data, 1):
            # 1. 获取到当前层为止，每个beam（前缀）的累计对数概率
            if 'topk_log_probs' not in layer:
                raise KeyError(f"eval_data 第 {layer_idx} 层缺少 'topk_log_probs'。")

            prefix_logp = layer['topk_log_probs']  # 形状: [B, K]
            Kbeams = prefix_logp.shape[1]

            # 2. 将对数概率转换为一个在 K 条 beam 上的概率分布
            #    这代表了模型对这 K 个候选前缀的偏好程度
            pi = F.softmax(prefix_logp / max(T, 1e-8), dim=1).clamp_min(eps)  # 形状: [B, K]

            # 3. 计算这个前缀（beam）分布的熵 H(pi)
            #    注意：这是对 K 个概率值求熵，而不是对词汇表
            H_prefix = - (pi * pi.log()).sum(dim=1)  # 形状: [B]

            # 4. 取其负值，得到“前缀负熵”
            neg_H_prefix = -H_prefix  # 形状: [B]

            # 5. 为了与其它逐 beam 指标对齐，将逐样本的分数扩展到 K 列
            neg_H_prefix_expanded = neg_H_prefix.unsqueeze(1).repeat(1, Kbeams)  # 形状: [B, K]

            # 6. 保存结果
            out[f'neg_entropy_prefix@{layer_idx}'] = neg_H_prefix_expanded.detach().cpu()

        return out


    # >>> 逐层 self_certainty_kl
    # def calculate_self_certainty_per_layer(self, eval_data):
    #     out = {}
    #     for layer_idx, layer in enumerate(eval_data, 1):
    #         probs = _safe_softmax(layer['all_beam_logits'], dim=-1)  # [B,K,V]
    #         V = probs.size(-1)
    #         ent = _entropy_from_probs(probs, dim=-1)  # [B,K]
    #         logV = torch.log(torch.tensor(float(V), device=probs.device, dtype=probs.dtype))
    #         kl = logV - ent  # [B,K]
    #         out[f'self_certainty_kl@{layer_idx}'] = kl.cpu()
    #     return out

    # 5. 前缀粒度 self_certainty_kl
    def calculate_self_certainty_per_layer(self, eval_data, temperature=None, has_start_token=True):
        """
        Self-Certainty（前缀 KL）逐层计算：
        先用本层累计 logP 做“在线截断的重要性权重” \pi^{(i)}，估计前缀分布 \hat P_i；
        再算 SC_i = i * log(V_i) - H(\hat P_i)（V_i 用该层 vocab 大小）。
        输出按样本是 [B]，为便于与其它逐 beam 指标对齐，这里把同一个样本的值 repeat 到 K 列，返回 [B,K]。
        返回：
            {
              'self_certainty_kl@1': Tensor[B,K],
              ...
            }
        • Accuracy（样本级）：ndcg_prefix_rank@K_i
            → ECE_prefix@i（推荐）
        • 可选：若 config['metrics'] 包含 'self_certainty_rank'，同步输出 rank 打分（逐 beam，用于 WQD）
        """
        out = {}
        T = float(self.config.get('self_certainty_T', 1.0)) if temperature is None else float(temperature)
        eps = 1e-12

        for layer_idx, layer in enumerate(eval_data, 1):
            # 1) 该层的“前缀累计 logP”（模型 generate 已存）
            if 'topk_log_probs' not in layer:
                # 若缺失，可按需回退为上一层累计 + 当前步选中 token 的 logP
                raise KeyError(f"eval_data[{layer_idx}] missing 'topk_log_probs' needed by self-certainty.")

            prefix_logp = layer['topk_log_probs']  # [B, K]
            Bsz, Kbeams = prefix_logp.shape

            # 2) 重要性权重（在线截断）：pi^{(i)}_b \propto exp( (1/T) * prefix_logp )
            pi = F.softmax(prefix_logp / max(T, 1e-8), dim=1).clamp_min(eps)  # [B, K]

            # 3) 估计前缀分布的熵 H(\hat P_i) = -sum_b pi_b log pi_b （按样本）
            H = - (pi * pi.log()).sum(dim=1)  # [B]

            # 4) i * log(K)：K 取该层 vocab 大小（与 LC-Rec 每层 256 一致）
            #    更稳健地从当前层 logits 推断 V
            if 'all_beam_logits' in layer:
                V = layer['all_beam_logits'].size(-1)
            else:
                # 退路：从 tokenizer/配置中获取
                V = int(getattr(self.tokenizer, 'vocab_size', 256))

            const_term = layer_idx * torch.log(torch.tensor(float(V), device=prefix_logp.device))  # 标量（nats）
            sc_per_sample = const_term - H  # [B]

            # 5) 为与下游（逐 beam）对齐，复制到每个 beam： [B] -> [B, K]
            sc_per_beam = sc_per_sample.unsqueeze(1).repeat(1, Kbeams)  # [B, K]
            out[f'self_certainty_kl@{layer_idx}'] = sc_per_beam.detach().cpu()

            # 6) （可选）逐 beam 的“前缀打分”（式 (10)）：用于 WQD/重排序
            #    score_b = log pi_b + i * log K
            if 'self_certainty_rank' in self.config.get('metrics', []):
                per_beam_score = pi.log() + const_term  # [B, K]
                out[f'self_certainty_rank@{layer_idx}'] = per_beam_score.detach().cpu()

            # （可选）调试：导出 pi
            if 'self_certainty_pi' in self.config.get('metrics', []):
                out[f'prefix_weight@{layer_idx}'] = pi.detach().cpu()

        return out

    # 6. beam_weight [B,K]
    def calculate_beam_weight_per_layer(self, eval_data, temperature: float = 1.0):
        """
        使用每层的累计 log_prob 计算前缀权重 \tilde{pi}^{(i)} = softmax(cum_logp / T)，返回 [B,K]。
        需确保 layer['topk_log_probs'] 表示“到当前层”的累积 log_prob；若你保存的是 step 的，需要在生成端累加。
        •	Accuracy（最终）：match@1（0/1）
            → WQD_final@i（强推）：前缀权重天然应该把“真前缀”的 beam 排前面。
    	•	Accuracy（同层）：意义一般（它是前缀权重不是“下一 token”概率），不建议配 token@1 做 ECE。
        """
        out = {}
        for i, layer in enumerate(eval_data, 1):
            logp = layer['topk_log_probs']  # [B,K]
            weights = torch.softmax(logp / temperature, dim=-1)  # [B,K]
            out[f'beam_weight@{i}'] = weights.cpu()
        return out

    # === NEW: 样本级 MSP 聚合（返回 [B,K]，每样本同值重复到 K 列以兼容 CSV）===
    def aggregate_msp_to_sample_per_layer(self, eval_data, how: str = "top1", temperature: float = 1.0):
        """
        把每层 [B,K] 的 MSP（逐 beam）聚合为“样本级”一个数（Top-1 / 平均 / 权重平均），
        再 repeat 到 [B,K] 以对齐输出。
        返回：
            {
              'msp_top1@i' or 'msp_mean@i' or 'msp_weighted@i': Tensor[B,K]
            }
        • Accuracy（样本级）：ndcg_prefix_rank@K_i
          → ECE_prefix@i（推荐）
        """
        import torch
        import torch.nn.functional as F

        out = {}
        for layer_idx, layer in enumerate(eval_data, 1):
            probs = _safe_softmax(layer['all_beam_logits'], dim=-1)  # [B,K,V]
            msp, _ = probs.max(dim=-1)  # [B,K]

            if how == "top1":
                s = msp[:, 0]  # [B]
                key = f'msp_top1@{layer_idx}'
            elif how == "mean":
                s = msp.mean(dim=-1)  # [B]
                key = f'msp_mean@{layer_idx}'
            elif how == "weighted":
                if 'topk_log_probs' not in layer:
                    raise KeyError(f"eval_data 第 {layer_idx} 层缺少 'topk_log_probs'。")
                w = torch.softmax(layer['topk_log_probs'] / max(temperature, 1e-8), dim=-1)  # [B,K]
                s = (msp * w).sum(dim=-1)  # [B]
                key = f'msp_weighted@{layer_idx}'
            else:
                raise ValueError(f"Unknown how={how}")

            K = msp.size(1)
            s_expand = s.unsqueeze(1).repeat(1, K).cpu()  # [B,K]
            out[key] = s_expand
        return out

    def calculate_msp_top1(self, eval_data):
        """包装函数：调用核心聚合函数，计算 Top-1 Beam 的 MSP"""
        return self.aggregate_msp_to_sample_per_layer(eval_data, how="top1")

    def calculate_msp_mean(self, eval_data):
        """包装函数：调用核心聚合函数，计算所有 Beam 的 MSP 平均值"""
        return self.aggregate_msp_to_sample_per_layer(eval_data, how="mean")

    def calculate_msp_weighted(self, eval_data):
        """包装函数：调用核心聚合函数，计算所有 Beam 的 MSP 加权平均值"""
        return self.aggregate_msp_to_sample_per_layer(eval_data, how="weighted")


    def _calculate_aggseq_final_for_token(self, token_vec, pos_idx, final_beams, final_log_probs, has_start_token=True):
        """
        为一批 token（[B]）计算第 pos_idx 位置的 AggSeq-Final 分数（[B]）。
        final_beams:    [B, K, L]   (包含 <start> 的完整序列)
        final_log_probs:[B, K]      (每条最终 beam 的 log 概率)
        pos_idx:        0-based 位置（与 labels 对齐）
        has_start_token:若 True，则在 final_beams 里用 pos_idx+1 对齐
        """
        B, K, L = final_beams.shape
        # 选择对齐的位置：是否跳过 start token
        take_pos = pos_idx + 1 if has_start_token else pos_idx
        if take_pos >= L:
            # 超界时给 0 分（也可按需改成 nan）
            return torch.zeros(B, device=final_beams.device, dtype=final_log_probs.dtype)

        # matches: [B, K]，第 take_pos 位置是否等于各样本 token
        matches = (final_beams[:, :, take_pos] == token_vec.view(B, 1))  # 广播比较

        # 对数空间求 sum_{匹配的beam} p(y_hat|x) / sum_{所有beam} p(y_hat|x)
        matched_final_log_probs = torch.where(
            matches, final_log_probs,
            torch.tensor(float('-inf'), device=final_log_probs.device, dtype=final_log_probs.dtype)
        )  # [B, K]

        log_sum_matched = torch.logsumexp(matched_final_log_probs, dim=-1)  # [B]
        log_sum_total = torch.logsumexp(final_log_probs, dim=-1)  # [B]
        return torch.exp(log_sum_matched - log_sum_total)  # [B]

    def calculate_expected_aggseq_per_layer(self, eval_data, k_local=10):
        """
        计算 E-AggSeq：对每层 Top-k_local 候选 token 的 AggSeq 分数做 softmax 权重加权期望。
        输出样本级 [B]，再扩展到 [B,K]：
            {
              'e_aggseq@1': Tensor[B,K],
              ...
            }
        • 语义：与“最终分布/跨层聚合”相关的样本级置信度
        • Accuracy（样本级）：ndcg_prefix_rank@K_i → ECE_prefix@i（推荐）
        """
        final_beams_data = eval_data[-1]
        final_beams = final_beams_data['topk_sequences']  # [B, K, L]
        final_log_probs = final_beams_data['topk_log_probs']  # [B, K]

        B, K, L = final_beams.shape
        e_aggseq_scores = {}

        for i, layer_data in enumerate(eval_data):
            # 1) 取本层“局部候选”的 logits：优先 step_logits，否则退回最优路径的 all_beam_logits
            if 'step_logits' in layer_data:
                step_logits = layer_data['step_logits'][:, 0, :]  # [B, V]
            else:
                step_logits = layer_data['all_beam_logits'][:, 0, :]  # [B, V]

            # 2) k_local 限幅到 vocab 大小
            V = step_logits.size(-1)
            k_use = min(k_local, V)

            topk_logits, topk_indices = torch.topk(step_logits, k=k_use, dim=-1)  # [B, k_use], [B, k_use]
            local_weights = F.softmax(topk_logits, dim=-1)  # [B, k_use]

            # 3) 加权期望
            layer_final_scores = torch.zeros(B, device=final_beams.device)  # [B]
            for j in range(k_use):
                cur_tokens = topk_indices[:, j]  # [B]
                cur_weights = local_weights[:, j]  # [B]
                # 注意这里传 0-based 的位置索引 i
                agg_seq_scores = self._calculate_aggseq_final_for_token(
                    cur_tokens, i, final_beams, final_log_probs
                )  # [B]
                layer_final_scores += cur_weights * agg_seq_scores

            # 4) 扩到 [B, K]，满足后续 WQD/ECE 需要“逐 beam 列”
            e_aggseq_scores[f'e_aggseq@{i + 1}'] = layer_final_scores.detach().cpu().unsqueeze(1).repeat(1, K)

        return e_aggseq_scores

    def calculate_expected_aggspan_per_layer(self, eval_data, k_local=10):
        """
        计算 E-AggSpan：对每层 Top-k_local 候选 token 的 AggSpan 分数做 softmax 权重加权期望。
          - 上下文权重来自“前一层”的 beam 分布 softmax(prev_log_probs)
          - 条件概率来自“当前层”的 all_beam_logits softmax，正确按 dim=2 gather
        输出样本级 [B]，再扩展到 [B,K]：
            {
              'e_aggspan@2': Tensor[B,K],
              ...
            }
        • 语义：与“最终分布/跨层聚合”相关的样本级置信度
        • Accuracy（样本级）：ndcg_prefix_rank@K_i → ECE_prefix@i（推荐）
        """
        if len(eval_data) < 2:
            return {}

        e_aggspan_scores = {}

        for i in range(1, len(eval_data)):
            layer_num = i + 1

            # 1) 上下文权重：前一层
            prev_layer_data = eval_data[i - 1]
            prev_beam_log_probs = prev_layer_data['topk_log_probs']  # [B, K]
            context_weights = F.softmax(prev_beam_log_probs, dim=-1)  # [B, K]

            # 2) 当前层候选：优先最优路径的 logits 选候选；k_local 限幅
            current_layer_data = eval_data[i]
            logits_from_best = current_layer_data['all_beam_logits'][:, 0, :]  # [B, V]
            V = logits_from_best.size(-1)
            k_use = min(k_local, V)

            topk_logits, topk_indices = torch.topk(logits_from_best, k=k_use, dim=-1)  # [B, k_use]
            local_weights = F.softmax(topk_logits, dim=-1)  # [B, k_use]

            # 3) 所有 beam 的条件概率分布（当前层）
            all_beam_probs_current_step = F.softmax(current_layer_data['all_beam_logits'], dim=-1)  # [B, K, V]

            B, K, _ = all_beam_probs_current_step.shape
            layer_final_scores = torch.zeros(B, device=context_weights.device)  # [B]

            for j in range(k_use):
                candidate_tokens = topk_indices[:, j]  # [B]
                p_prime = local_weights[:, j]  # [B]

                # 🔴 关键修复：正确地在 dim=2 取每个 beam 的 p(token|x,z)
                index = candidate_tokens.view(B, 1, 1).expand(B, K, 1)  # [B, K, 1]
                conditional_probs = all_beam_probs_current_step.gather(  # [B, K, 1]
                    dim=2, index=index
                ).squeeze(-1)  # [B, K]

                # AggSpan = Σ_z  w(z|x) * p(token|x,z)
                aggspan_scores = torch.sum(context_weights * conditional_probs, dim=-1)  # [B]

                layer_final_scores += p_prime * aggspan_scores

            # 扩到 [B, K]
            e_aggspan_scores[f'e_aggspan@{layer_num}'] = layer_final_scores.detach().cpu().unsqueeze(1).repeat(1, K)

        return e_aggspan_scores

    def _prefix_mass_from_final(self, curr_prefixes, final_beams, final_log_probs, has_start_token=True, layer_idx=0,
                                final_temperature: float = 1.0):
        """
        计算“单 prefix 分数” s_k ：
        对于当前层 i 的每个 prefix（K 条），在最终 K 条完整 beam 中，前 i 位与之完全一致的那些 beam 的
        归一化最终权重之和。返回 [B, K]。
        - curr_prefixes: [B, K, i_len_cur]（通常来自 eval_data[i]['topk_sequences'] 的前 i 位）
        - final_beams:   [B, K, L]        （最终完整序列，含 <start>）
        - final_log_probs: [B, K]         （最终 beam 的 log 概率）
        - has_start_token: 最终序列是否在 0 位含 <start>；若是，则前缀比较时对 final 侧取 [:, :, 1:i+1]
        - layer_idx: 0-based（用于对齐前缀长度）
        - final_temperature: 最终 beam 归一化的温度
        """
        B, K, L = final_beams.shape
        i = int(layer_idx)  # 0-based
        # 取最终序列的前 i 位（考虑是否跳过 start）
        if has_start_token:
            final_prefixes = final_beams[:, :, 1:i + 1]  # [B, K, i]
        else:
            final_prefixes = final_beams[:, :, :i]  # [B, K, i]

        # batched 等长比较：得到 [B, K, K] 的前缀全等矩阵
        # curr_prefixes:  [B, K, i] -> [B, K, 1, i]
        # final_prefixes: [B, K, i] -> [B, 1, K, i]
        eq_mat = (curr_prefixes.unsqueeze(2) == final_prefixes.unsqueeze(1)).all(dim=-1).float()  # [B, K, K]

        # 最终 beam 归一化权重 w（可调温度）
        w_final = F.softmax(final_log_probs / max(final_temperature, 1e-8), dim=-1)  # [B, K]

        # 单 prefix 分数：对 K' 维做加权和
        # s_k = Σ_{k'} 1{prefix_k == final_prefix_{k'}} * w_final[k']
        s_per_prefix = torch.bmm(eq_mat, w_final.unsqueeze(-1)).squeeze(-1)  # [B, K]
        return s_per_prefix

    def calculate_e_aggseq_prefix(self, eval_data, temperature: float = 1.0,
                                                   final_temperature: float = 1.0, has_start_token: bool = True):
        """
        改造版 E-AggSeq（Prefix-level，联合概率驱动）：
        在第 i 层：
          • 前缀权重（归一化联合概率）：π^{(i)} = softmax( topk_log_probs^{(i)} / T )  -> [B, K]
          • 单 prefix 分数 s_k ：该 prefix 在“最终 K 条完整序列”的前 i 位中出现的概率质量（以最终 softmax 权重计） -> [B, K]
          • 样本级期望：E_i = Σ_k π^{(i)}_k * s_k  -> [B]
        返回时把 E_i 扩成 [B, K] 以与其它逐 beam 指标对齐：
            { f'e_aggseq_prefix@{i+1}': Tensor[B, K] }

        参数：
          - temperature：前缀分布 π 的温度（默认 1.0）
          - final_temperature：最终 beam 归一化的温度（默认 1.0）
          - has_start_token：最终序列是否在第 0 位含 <start>（若是，对最终前缀取 1:i+1）
        """
        out = {}
        # 最终层数据：用于取完整序列和最终权重
        final_data = eval_data[-1]
        final_beams = final_data['topk_sequences']  # [B, K, L]
        final_log_probs = final_data['topk_log_probs']  # [B, K]

        B, K, L = final_beams.shape

        for i, layer_data in enumerate(eval_data):  # i: 0-based
            layer_num = i + 1

            # 1) 当前层的前缀 tokens：来自该层的 topk 序列，取前 i 位
            #    注意：通常 topk_sequences 的第 0 位是 <start>，因此当前层的“前 i 位”在 curr 侧就是 [:, :, 1:i+1]
            if has_start_token:
                curr_prefixes = layer_data['topk_sequences'][:, :, 1:layer_num]  # [B, K, i]
            else:
                curr_prefixes = layer_data['topk_sequences'][:, :, :i]  # [B, K, i]

            # 2) 前缀联合概率的截断分布 π^{(i)}（来自累计前缀 logprob）
            if 'topk_log_probs' not in layer_data:
                raise KeyError(f"eval_data[{layer_num}] 缺少 'topk_log_probs'，无法计算 prefix 权重。")
            prefix_logp = layer_data['topk_log_probs']  # [B, K]
            pi = F.softmax(prefix_logp / max(temperature, 1e-8), dim=-1)  # [B, K]

            # 3) 单 prefix 分数 s_k ：该 prefix 在最终 beams 的前 i 位中占的概率质量
            s_per_prefix = self._prefix_mass_from_final(
                curr_prefixes=curr_prefixes,
                final_beams=final_beams,
                final_log_probs=final_log_probs,
                has_start_token=has_start_token,
                layer_idx=i,
                final_temperature=final_temperature
            )  # [B, K]

            # 4) 样本级期望：Σ_k π_k * s_k
            e_sample = (pi * s_per_prefix).sum(dim=-1)  # [B]

            # 5) 扩到 [B, K] 以对齐输出
            out[f'e_aggseq_prefix@{layer_num}'] = e_sample.detach().cpu().unsqueeze(1).repeat(1, K)

            # （可选）若想导出中间量便于分析/画图，可顺带输出：
            # out[f'prefix_weight@{layer_num}'] = pi.detach().cpu()             # [B, K]
            # out[f'prefix_consistency@{layer_num}'] = s_per_prefix.detach().cpu()  # [B, K]

        return out
    # >>> 新增（放在 Evaluator 类里）：
    def calculate_ndcg_prefix_rank_per_layer(self, eval_data, labels, k):
        """
        前缀匹配版 NDCG（样本级 [B]）：
          在第 i 层，比较真实前缀 labels[:, :i]（若含 start 则对应 1:i）与每个 beam 的前缀是否完全相等；
          把匹配的那些 beam 按 beam 位次给 DCG 分数 1/log2(r+1)，对前 k 个 beam 求和；
          输出：
            {
              f'ndcg_prefix_rank@{k}_{i}': Tensor[B]
            }
        注意：如果你的 topk_sequences 第 0 位是 start_token，则取 pred[:, :, 1:i+1] 对齐。
        """
        layer_ndcgs = {}
        B = labels.shape[0]
        max_layers = min(len(eval_data), labels.size(1))

        for i in range(max_layers):
            layer_data = eval_data[i]
            layer_num = i + 1
            true_prefix = labels[:, :layer_num].detach()
            pred_prefixes = layer_data['topk_sequences'][:, :, 1:layer_num + 1].detach()

            matches = (true_prefix.unsqueeze(1) == pred_prefixes).all(dim=-1).float()

            K = matches.shape[1]
            k_use = min(k, K)
            ranks = torch.arange(1, K + 1, device=matches.device).float()
            dcg_weights = 1.0 / torch.log2(ranks + 1.0)

            layer_dcg = matches[:, :k_use] * dcg_weights[:k_use]
            ndcg_scores = layer_dcg.sum(dim=1)
            layer_ndcgs[f'ndcg_prefix_rank@{k}_{layer_num}'] = ndcg_scores.cpu()

        return layer_ndcgs


    # >>> 新增（放在 Evaluator 类里）：
    def calculate_ndcg_token_per_beam(self, eval_data, labels, k):
        """
        token@K 搜索版 NDCG（逐 beam [B,K]）：
        - 在第 i 层，用 all_beam_logits 取每个 beam 的 top-k token；
        - 若真实 token（labels[:, i]）出现在该 beam 的 top-k 中，得分 = 1/log2(rank+2)；
        - 输出字典：f'ndcg_token_per_beam@{k}_{i}' -> [B, K].
        """
        layer_ndcgs = {}
        B = labels.shape[0]

        # ✅ 只跑到真实标签长度（例如 4 层），避免越界到第 5 层
        max_layers = min(len(eval_data), labels.size(1))

        for i in range(max_layers):
            layer_data = eval_data[i]
            layer_num = i + 1
            gold_tok = labels[:, i]  # [B]

            logits = layer_data['all_beam_logits']  # [B, K, V]
            B_, K, V = logits.shape

            k_use = min(k, V)
            topk_vals, topk_idx = torch.topk(logits, k=k_use, dim=-1)  # [B, K, k_use]

            gold_expand = gold_tok.view(B, 1, 1).expand(B, K, k_use)  # [B, K, k_use]
            hit = (topk_idx == gold_expand)  # [B, K, k_use]
            any_hit = hit.any(dim=-1)  # [B, K]

            ndcg = torch.zeros(B, K, device=logits.device, dtype=logits.dtype)
            if any_hit.any():
                large = torch.full_like(hit, fill_value=10 ** 9)
                ranks = torch.where(hit, torch.arange(k_use, device=hit.device), large).min(dim=-1).values  # [B, K]
                ndcg = torch.where(any_hit, 1.0 / torch.log2(ranks.float() + 2.0), ndcg)

            layer_ndcgs[f'ndcg_token_per_beam@{k}_{layer_num}'] = ndcg.cpu()

        return layer_ndcgs

    def calculate_ndcg_per_layer(self, eval_data, labels, k):
        """
        兼容旧接口：返回键名为 ndcg_layer@{k}_{i} 的逐 beam 指标（[B, K]），
        实际上复用 token@K 版的实现。
        """
        token_dict = self.calculate_ndcg_token_per_beam(eval_data, labels, k)  # keys: ndcg_token_per_beam@{k}_{i}
        out = {}
        for key, tensor in token_dict.items():
            # 别名：ndcg_token_per_beam -> ndcg_layer
            alias = key.replace('ndcg_token_per_beam', 'ndcg_layer')
            out[alias] = tensor
        return out

    """ 新增结束 """

    # >>> 新增：整序列匹配矩阵 [B,K]，完全一致为1，否则0
    def calculate_match_matrix(self, topk_sequences, labels):
        """
        返回 [B, K]，整序列完全一致为1，否则0。
        自动处理“预测包含起始token而label不含”的对齐问题。
        """
        # 【修改】自动对齐长度：若预测比标签多1位（通常是起始token），就丢掉预测的第0位
        L_pred = topk_sequences.size(-1)
        L_gold = labels.size(-1)

        if L_pred == L_gold + 1:
            # 预测含起始token，标签不含：丢掉预测的第0位
            pred_cmp = topk_sequences[:, :, 1:]  # [B, K, L_gold]
            gold_cmp = labels  # [B, L_gold]
        else:
            # 兜底：按最短长度对齐（防极端数据）
            L = min(L_pred, L_gold)
            pred_cmp = topk_sequences[:, :, :L]  # [B, K, L]
            gold_cmp = labels[:, :L]  # [B, L]

        expanded = gold_cmp.unsqueeze(1).expand(-1, topk_sequences.size(1), -1)  # [B, K, L*]
        match = (pred_cmp == expanded).all(dim=-1).float()  # [B, K]
        return match

    def calculate_pos_index(self, preds, labels):
        # 这个函数保持不变，用于计算传统指标
        preds = preds.detach().cpu()
        labels = labels.detach().cpu()
        assert preds.shape[1] == self.maxk, f"preds.shape[1] = {preds.shape[1]} != {self.maxk}"

        pos_index = torch.zeros((preds.shape[0], self.maxk), dtype=torch.bool)
        for i in range(preds.shape[0]):
            cur_label = labels[i].tolist()
            if self.eos_token in cur_label:
                eos_pos = cur_label.index(self.eos_token)
                cur_label = cur_label[:eos_pos]
            for j in range(self.maxk):
                cur_pred = preds[i, j].tolist()
                if cur_pred == cur_label:
                    pos_index[i, j] = True
                    break
        return pos_index

    def recall_at_k(self, pos_index, k):
        # 这个函数保持不变
        return pos_index[:, :k].sum(dim=1).cpu().float()

    def ndcg_at_k(self, pos_index, k):
        # 这个函数保持不变
        ranks = torch.arange(1, pos_index.shape[-1] + 1).to(pos_index.device)
        dcg = 1.0 / torch.log2(ranks + 1)
        dcg = torch.where(pos_index, dcg, 0)
        return dcg[:, :k].sum(dim=1).cpu().float()

    # 【新增】计算第一个Semantic ID准确率的新方法
    def recall_at_k_for_c1(self, preds, labels, k):
        """
        计算在Top-K个预测结果中，第一个Semantic ID被成功预测的召回率（准确率）。

        Args:
            preds (torch.Tensor): 预测的Semantic ID序列，形状 [batch_size, top_k_max, n_digits]
            labels (torch.Tensor): 真实的Semantic ID序列，形状 [batch_size, n_digits]
            k (int): Top-K中的K值

        Returns:
            torch.Tensor: 一个形状为 [batch_size] 的张量，每个元素是0或1，
                          表示该样本的第一个Semantic ID是否在Top-K预测中命中。
        """
        # 将数据移到CPU并分离梯度，以防万一
        preds = preds.detach().cpu()
        labels = labels.detach().cpu()

        # 提取所有预测结果中的第一个Semantic ID
        # preds[:, :k, 0] 的意思是：
        # - :     取所有batch
        # - :k    取前k个预测结果
        # - 0     取每个预测结果的第0位（即第一个Semantic ID）
        # 结果形状: [batch_size, k]
        pred_c1s = preds[:, :k, 0]

        # 提取所有真实标签中的第一个Semantic ID
        # labels[:, 0] 的形状是 [batch_size]，我们需要将其扩展一维以进行广播比较
        # 结果形状: [batch_size, 1]
        label_c1 = labels[:, 0].unsqueeze(-1)

        # 比较：对于batch中的每个样本，检查其真实的label_c1是否存在于k个预测的pred_c1s中
        # (pred_c1s == label_c1) 会进行广播比较，得到一个形状为 [batch_size, k] 的布尔张量
        # .any(dim=1) 会在k这个维度上进行“或”操作。只要k个预测中有一个命中，结果就是True
        # 结果形状: [batch_size]
        hits = (pred_c1s == label_c1).any(dim=1)

        # 将布尔值 (True/False) 转换为浮点数 (1.0/0.0)
        return hits.float()

    """【confidence 修改 8.4】"""
    # 【修改】主评估函数 calculate_metrics
    # ===================== 【关键修改区域】 =====================
    def calculate_metrics(self, preds, labels, eval_data=None):
        """
        根据配置计算所有指定的指标。这是唯一的评估入口。
        """
        results = {}

        # Part 1: 计算传统的整序列指标
        traditional_metrics = {'recall', 'ndcg', 'recall_c1'}
        if any(m in self.config['metrics'] for m in traditional_metrics):
            pos_index = self.calculate_pos_index(preds, labels)
            for metric in traditional_metrics:
                if metric in self.config['metrics']:
                    for k in self.config['topk']:
                        key = f"{metric}@{k}"
                        if metric == 'recall_c1':
                            results[key] = self.recall_at_k_for_c1(preds, labels, k)
                        else:
                            results[key] = self.metric2func[metric](pos_index, k)

        # Part 2: 计算所有逐层指标 (如果有eval_data)
        if eval_data:
            k_for_layers = self.config.get('confidence_top_k', max(self.config['topk']))

            # 计算逐层准确度指标
            if 'ndcg_layer' in self.config['metrics']:
                results.update(self.calculate_ndcg_per_layer(eval_data, labels, k_for_layers))

            if 'ndcg_prefix_rank' in self.config['metrics']:
                results.update(self.calculate_ndcg_prefix_rank_per_layer(eval_data, labels, k_for_layers))

            # 计算逐层置信度指标
            confidence_metrics = {'msp_layer', 'self_certainty_kl', 'self_certainty_rank',
                                  'neg_entropy', 'neg_perplexity', 'e_aggseq', 'e_aggspan', 'e_aggseq_prefix'}
            for metric in confidence_metrics:
                if metric in self.config['metrics']:
                    # 使用 getattr 动态调用对应的计算函数
                    # 例如，当 metric 是 'msp_layer' 时, 调用 self.calculate_msp_per_layer(eval_data)
                    calculation_func = getattr(self, f"calculate_{metric}", None)
                    if calculation_func:
                        results.update(calculation_func(eval_data))

        # Part 3: 补充计算 match@1
        if eval_data:
            match_mat = self.calculate_match_matrix(
                topk_sequences=eval_data[-1]['topk_sequences'],
                labels=labels
            )
            results['match@1'] = match_mat

        return results

    # ===================== 【修改结束】 =====================
    """ 替换结束 """

    # # 【recall_c1修改】修改主计算函数，使其能调用新的指标计算方法
    # def calculate_metrics(self, preds, labels):
    #     """
    #     根据配置计算所有指定的指标。
    #     """
    #     results = {}
    #     # 为传统指标计算 pos_index (全ID匹配)
    #     pos_index = self.calculate_pos_index(preds, labels)
    #
    #     # 遍历config中要求计算的所有指标
    #     for metric in self.config['metrics']:
    #         for k in self.config['topk']:
    #             key = f"{metric}@{k}"
    #             # 如果是传统指标，使用pos_index进行计算
    #             if metric in ['recall', 'ndcg']:
    #                 results[key] = self.metric2func[metric](pos_index, k)
    #             # 如果是我们新增的指标，直接调用新方法
    #             elif metric == 'recall_c1':
    #                 # 新方法直接使用preds和labels，而不是pos_index
    #                 results[key] = self.metric2func[metric](preds, labels, k)
    #     return results
import sys  # <--- 在这里添加
from collections import defaultdict, OrderedDict

