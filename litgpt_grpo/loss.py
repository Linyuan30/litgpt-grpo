# Copyright (c) 2026
#
# GRPO 的策略更新损失：clipped policy gradient + KL 惩罚。
#
# 这是训练循环里第二个"从零暴露算法本质"的文件（第一个是 advantage.py）。
# 把 DeepSeekMath 论文里 GRPO 的目标函数拆成两块分别实现，方便对照阅读：
#   1. policy_gradient_loss()：PPO 式 clipped surrogate objective，
#      用 advantage.py 算出来的组内相对优势替代 PPO 里 Critic 估计的 advantage。
#   2. kl_penalty()：相对 reference 模型（一般是 SFT 后、训练开始前的模型）的
#      KL 散度惩罚，防止策略在 RL 训练中跑飞、语言能力崩坏。
#
# 两者的组合（loss = -policy_gradient_loss + kl_coef * kl_penalty）就是 GRPO 的完整训练目标，
# 不依赖任何 RL 框架，全部是纯 PyTorch tensor 运算。

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class GRPOLossConfig:
    """GRPO loss 的可调超参，对应主线项目 run_grpo.sh 里的同名参数，便于做消融实验。"""

    clip_ratio: float = 0.2
    """PPO 式 clip 范围：新旧策略概率比被裁剪到 [1-clip_ratio, 1+clip_ratio] 之内，
    防止单次梯度更新让策略变化过大（尤其是本项目默认每个 batch 只做 1 次梯度更新，
    这个裁剪在多次 off-policy 更新 / 重要性采样场景下更关键，这里保留是为了和标准
    PPO/GRPO 实现对齐，方便阅读者做迁移对比）。"""

    kl_coef: float = 0.001
    """KL 惩罚系数，对应主线 run_grpo.sh 里的 KL_LOSS_COEF，默认沿用同一数值。"""

    kl_type: str = "low_var_kl"
    """KL 估计方式：
        - "k1": 最朴素的估计 log(pi_ref) - log(pi)（有偏但计算最简单）
        - "k3" / "low_var_kl": Schulman 提出的低方差无偏估计
          kl = exp(log_ratio) - log_ratio - 1，其中 log_ratio = log(pi_ref) - log(pi)
          恒 >= 0，比 k1 数值更稳定，是目前 GRPO/PPO 实践中的主流选择，
          与主线 run_grpo.sh 的 `kl_loss_type=low_var_kl` 保持一致。
    """


def masked_mean(values: torch.Tensor, mask: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    """对齐 padding mask 后求均值，rollout 的 response 长度不一致时必须用这个而不是直接 .mean()。"""
    mask = mask.to(values.dtype)
    if dim is None:
        return (values * mask).sum() / mask.sum().clamp(min=1.0)
    return (values * mask).sum(dim=dim) / mask.sum(dim=dim).clamp(min=1.0)


def approx_kl_divergence(
    log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    kl_type: str = "low_var_kl",
) -> torch.Tensor:
    """逐 token 计算当前策略与 reference 策略之间的近似 KL 散度。

    Args:
        log_probs: 当前策略下，每个生成 token 的 log-prob，shape (batch, seq_len)。
        ref_log_probs: reference 策略（训练开始前的 SFT 模型，冻结不更新）下，
            对同一批 token 的 log-prob，shape 与 log_probs 相同。
        kl_type: 见 GRPOLossConfig.kl_type 的说明。

    Returns:
        每个 token 位置的 KL 估计值，shape 与输入相同，恒 >= 0（当 kl_type="low_var_kl" 时）。
    """
    log_ratio = ref_log_probs - log_probs  # log(pi_ref / pi)

    if kl_type == "k1":
        # 最朴素估计，可能为负，方差较大
        return -log_ratio
    elif kl_type in ("k3", "low_var_kl"):
        # Schulman's low-variance unbiased KL estimator:
        # KL(pi || pi_ref) ≈ exp(log_ratio) - log_ratio - 1
        # 数学上恒 >= 0（由 exp(x) >= x + 1 保证），比朴素估计更稳定。
        return torch.exp(log_ratio) - log_ratio - 1
    else:
        raise ValueError(f"未知的 kl_type: {kl_type!r}，可选 'k1' 或 'low_var_kl'")


def policy_gradient_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_ratio: float = 0.2,
) -> torch.Tensor:
    """PPO 式 clipped surrogate objective，advantage 来自 GRPO 的组内归一化（advantage.py）。

    Args:
        log_probs: 当前（正在更新的）策略下，每个 response token 的 log-prob，shape (batch, seq_len)。
        old_log_probs: rollout 采样时的策略（更新前）下，同一批 token 的 log-prob，shape 相同。
            如果每个 batch 只做一次梯度更新（本项目 v1 默认行为），old_log_probs == log_probs 在
            更新前的那一次前向传播中数值相等，比值恒为 1，clip 不生效；这个参数的价值在于
            v2 如果支持多次 mini-batch 更新（PPO 式 inner epoch）时防止策略更新过猛。
        advantages: 每个 response 的标量 advantage（GRPO 组内归一化后的结果），
            shape (batch,)，会被 broadcast 到每个 token 位置。
        response_mask: 标记哪些 token 属于 response（而非 prompt/padding），shape (batch, seq_len)。
        clip_ratio: 见 GRPOLossConfig.clip_ratio。

    Returns:
        标量 loss（已经是"要最小化"的形式，即目标函数取了负号）。
    """
    # advantages 是每个 response 一个标量，broadcast 到该 response 的所有 token 位置
    advantages = advantages.unsqueeze(-1)  # (batch, 1) -> broadcast 到 (batch, seq_len)

    log_ratio = log_probs - old_log_probs
    ratio = torch.exp(log_ratio)  # pi_theta(a|s) / pi_theta_old(a|s)

    surrogate1 = ratio * advantages
    surrogate2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * advantages

    # 取 min 是 PPO/GRPO 的标准做法：防止 ratio 往对 advantage 有利的方向过度偏移时
    # 目标函数被无限拉高，从而限制单步更新幅度。
    token_objective = torch.min(surrogate1, surrogate2)

    # 先在 token 维度上做 mask 均值（每个 response 内部长度不同），再在 batch 维度上取平均
    per_sample_objective = masked_mean(token_objective, response_mask, dim=-1)  # (batch,)
    objective = per_sample_objective.mean()

    # 我们要最大化 objective，等价于最小化 -objective
    return -objective


def grpo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    config: GRPOLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """GRPO 完整训练目标：policy gradient loss + KL 惩罚，一次性算完并返回可供日志记录的指标。

    对应 大纲.md 1.2 节「Loss（策略更新）」：
        loss = -E[clip(ratio) * A] + kl_coef * KL(pi || pi_ref)

    Returns:
        (total_loss, metrics)：metrics 是一个 dict，包含 pg_loss / kl / clip_frac 等，
        直接喂给 wandb/fabric.log_dict 即可，不需要额外计算。
    """
    if config is None:
        config = GRPOLossConfig()

    pg_loss = policy_gradient_loss(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        advantages=advantages,
        response_mask=response_mask,
        clip_ratio=config.clip_ratio,
    )

    kl = approx_kl_divergence(log_probs=log_probs, ref_log_probs=ref_log_probs, kl_type=config.kl_type)
    kl_loss = masked_mean(kl, response_mask)

    total_loss = pg_loss + config.kl_coef * kl_loss

    with torch.no_grad():
        ratio = torch.exp(log_probs - old_log_probs)
        clipped = (ratio < 1.0 - config.clip_ratio) | (ratio > 1.0 + config.clip_ratio)
        clip_frac = masked_mean(clipped.float(), response_mask)

    metrics = {
        "loss/total": total_loss.detach(),
        "loss/pg": pg_loss.detach(),
        "loss/kl": kl_loss.detach(),
        "loss/clip_frac": clip_frac.detach(),
    }
    return total_loss, metrics


def compute_log_probs(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """从模型输出的 logits 中取出对应 token 的 log-prob，是调用上面几个 loss 函数前的必要预处理。

    Args:
        logits: 模型在时刻 t 对下一个 token 的预测分布，shape (batch, seq_len, vocab_size)。
            约定 logits[:, t, :] 预测的是 tokens[:, t+1]（标准的 next-token-prediction 对齐）。
        tokens: 实际生成/存在的 token id，shape (batch, seq_len)。

    Returns:
        log_probs: 每个位置 tokens[:, t+1] 在 logits[:, t, :] 下的 log-prob，
        shape (batch, seq_len - 1)，与 chunked_cross_entropy 的对齐方式一致
        （参考 litgpt/utils.py 中 SFT/预训练 loss 计算的位移写法）。

    显存说明：
        原始写法 `F.log_softmax(logits, dim=-1)` 会在 vocab_size 维度上展开一个与 logits
        等大的中间 tensor（Qwen3 vocab=152064，(batch, seq_len, 152064) 很容易 OOM）。
        这里改用 `F.cross_entropy(..., reduction="none")` 的 fused kernel——内部直接计算
        log-softmax 并 gather 目标 token，不会在显存里留下完整的 (batch, T, vocab) 中间张量，
        峰值显存仅为 (batch, seq_len) 大小的结果 tensor，节省约 seq_len 倍的中间显存。
    """
    # logits[:, :-1, :] 预测 tokens[:, 1:]
    # F.cross_entropy 期望 input: (N, C, ...), target: (N, ...)，这里把 seq_len 挪到第 2 维
    shift_logits = logits[:, :-1, :].transpose(1, 2)  # (batch, vocab, seq_len-1)
    shift_tokens = tokens[:, 1:]                       # (batch, seq_len-1)
    # cross_entropy = -log_prob[target]，所以取负号得到 log_prob
    return -F.cross_entropy(shift_logits, shift_tokens, reduction="none")  # (batch, seq_len-1)
