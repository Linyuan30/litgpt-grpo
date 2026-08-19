# Copyright (c) 2026
#
# GRPO 训练循环第一步：Rollout（采样）。
#
# 对一个 batch 的 prompt，每条 prompt 重复 group_size 次，用当前策略模型
# 自回归采样出 group_size 份不同的 response（依赖采样温度 > 0 带来的随机性），
# 然后调用 reward.py 打分，为下一步 advantage.py 的组内归一化做准备。
#
# 本文件只依赖 litgpt.model.GPT 的 forward 接口和 KV cache 机制，
# 不引入 vLLM（那是 大纲.md 里 v2 的可选增强，用于加速这一步）。
# 用 KV cache 做批量自回归生成，是 litgpt 自身 generate/base.py 里
# batched_generate_fn 的思路，这里简化重写以便直接拿到训练需要的
# response_mask，不绕 generator 接口。

from __future__ import annotations

from dataclasses import dataclass

import torch

from litgpt_grpo.reward import RuleReward, default_reward


@dataclass
class RolloutConfig:
    group_size: int = 8
    """GRPO 组内采样数量，对应主线 run_grpo.sh 的 ROLLOUT_N，是消融实验的核心变量。"""

    max_new_tokens: int = 512
    """每个 response 最多生成的 token 数。"""

    temperature: float = 1.0
    """采样温度。必须 > 0 才能让同一 prompt 的 group_size 份采样产生差异，
    这是 GRPO 组内比较的前提——如果 temperature=0（贪心解码），
    组内所有样本都完全相同，advantage 恒为 0，训练信号消失。"""

    top_k: int | None = None
    top_p: float = 1.0


@dataclass
class RolloutBatch:
    """一次 rollout 产出的完整数据，直接喂给 grpo.py 里的 loss 计算。"""

    response_ids: torch.Tensor
    """shape (batch_size * group_size, response_len)，右侧 padding。"""

    response_mask: torch.Tensor
    """shape 同上，标记哪些位置是真实生成的 token（1）而非 padding（0）。"""

    full_ids: torch.Tensor
    """prompt + response 拼接后的完整序列，shape (batch_size * group_size, prompt_len + response_len)，
    是喂给模型重新计算 log_probs（训练用）的输入。"""

    old_log_probs: torch.Tensor
    """rollout 时（更新前的策略）对每个生成 token 的 log-prob，shape (batch_size * group_size, response_len - ish)，
    与 response_mask 对齐，用于 loss.py 里的 ratio 计算。"""

    rewards: torch.Tensor
    """shape (batch_size * group_size,)，每个 response 的标量 reward。"""

    response_texts: list[str]
    """解码后的文本，便于日志打印 / 人工抽检 reward hacking 案例。"""


@torch.no_grad()
def generate_batch(
    model,
    prompt_ids: torch.Tensor,
    config: RolloutConfig,
    eos_id: int | None,
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """对一个左 padding 对齐的 prompt batch 做批量自回归采样，用 KV cache 加速。

    Args:
        model: litgpt.model.GPT 实例，调用方需保证已经 set_kv_cache。
        prompt_ids: shape (batch, prompt_len)，左侧 padding（见 data.py 的 grpo_collate_fn）。
        config: 采样超参。
        eos_id: 遇到该 token 即视为该条样本生成结束（后续位置用 pad_id 填充）。
        pad_id: response 部分的 padding token id。

    Returns:
        response_ids: (batch, max_new_tokens)，右侧 padding。
        response_mask: (batch, max_new_tokens)，1 表示真实生成的 token（含 eos），0 表示 padding。
        response_log_probs: (batch, max_new_tokens)，每个生成位置的 log-prob，padding 位置为 0。
    """
    device = prompt_ids.device
    batch_size, prompt_len = prompt_ids.shape

    response_tokens = torch.full((batch_size, config.max_new_tokens), pad_id, dtype=torch.int64, device=device)
    response_mask = torch.zeros((batch_size, config.max_new_tokens), dtype=torch.int64, device=device)
    response_log_probs = torch.zeros((batch_size, config.max_new_tokens), dtype=torch.float32, device=device)

    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    # Prefill：把整个 prompt 一次性喂进去，拿到第一个生成 token 的分布
    input_pos = torch.arange(0, prompt_len, device=device, dtype=torch.int64)
    logits = model(prompt_ids, input_pos)  # (batch, prompt_len, vocab)
    next_token, next_log_prob = _sample_with_log_prob(logits[:, -1, :], config)

    cur_pos = prompt_len
    for step in range(config.max_new_tokens):
        response_tokens[:, step] = torch.where(finished, pad_id, next_token)
        response_mask[:, step] = (~finished).long()
        response_log_probs[:, step] = torch.where(finished, torch.zeros_like(next_log_prob), next_log_prob)

        if eos_id is not None:
            finished = finished | (next_token == eos_id)
        if bool(finished.all()):
            break

        if step == config.max_new_tokens - 1:
            break

        # Decode 一步：只喂新 token 进去，靠 KV cache 拿到下一个 token 的分布。
        # 注意 input_pos 的形状必须是 (T,)（这里 T=1），而不是 (batch_size,)——
        # litgpt.model.GPT.forward 要求 input_pos.shape[-1] == idx.shape[1]，
        # batch 内所有样本共享同一个 position（因为是左 padding 对齐后的同步解码）。
        step_input_pos = torch.full((1,), cur_pos, device=device, dtype=torch.int64)
        logits = model(next_token.unsqueeze(-1), step_input_pos)
        next_token, next_log_prob = _sample_with_log_prob(logits[:, -1, :], config)
        cur_pos += 1

    return response_tokens, response_mask, response_log_probs


def _sample_with_log_prob(logits: torch.Tensor, config: RolloutConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """从 logits 中采样一个 token，并返回该 token 在采样分布下的 log-prob（training 需要，
    而不是重新做一次 teacher-forcing 前向才能拿到，rollout 阶段顺手记录更省一次计算）。
    """
    if config.top_k is not None:
        v, _ = torch.topk(logits, min(config.top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[..., [-1]], float("-inf"))

    if config.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        sorted_indices_to_remove = cumulative_probs > config.top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False
        indices_to_remove = sorted_indices_to_remove.scatter(-1, sorted_indices, sorted_indices_to_remove)
        logits = logits.masked_fill(indices_to_remove, float("-inf"))

    scaled_logits = logits / max(config.temperature, 1e-6)
    log_probs = torch.log_softmax(scaled_logits, dim=-1)
    probs = log_probs.exp()
    next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
    next_log_prob = torch.gather(log_probs, dim=-1, index=next_token.unsqueeze(-1)).squeeze(-1)
    return next_token, next_log_prob


def repeat_for_group(tensor: torch.Tensor, group_size: int) -> torch.Tensor:
    """把一个 (batch, ...) tensor 沿 batch 维展开成 (batch * group_size, ...)，
    使得同一个 prompt 连续重复 group_size 次——advantage.py 的 compute_group_relative_advantage
    要求的正是这种内存布局（见该文件的 docstring）。
    """
    return tensor.repeat_interleave(group_size, dim=0)


def repeat_list_for_group(items: list, group_size: int) -> list:
    """repeat_for_group 的 list 版本，用于 ground_truth 等非 tensor 字段。"""
    result = []
    for item in items:
        result.extend([item] * group_size)
    return result


def score_responses(
    response_texts: list[str],
    ground_truths: list[str],
    reward_fn: RuleReward | None = None,
) -> torch.Tensor:
    """对一批 response 文本打分，返回标量 reward tensor，供 advantage.py 使用。"""
    reward_fn = reward_fn or default_reward
    results = reward_fn.batch_score(response_texts, ground_truths)
    return torch.tensor([r.score for r in results], dtype=torch.float32)
