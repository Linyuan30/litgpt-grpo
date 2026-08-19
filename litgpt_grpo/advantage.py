# Copyright (c) 2026
#
# GRPO 的核心：组内相对优势（group-relative advantage）计算。
#
# 这是本项目存在的唯一理由——把 GRPO 相比 PPO 到底省了什么、算法本质是什么，
# 用不到 30 行代码暴露出来，不藏在任何 RL 框架的抽象层后面。
#
# ============================================================================
# GRPO vs PPO 的核心区别（详见 大纲.md 1.1节）
# ============================================================================
# PPO 需要一个单独训练的 Critic 模型来估计 value baseline V(s)，
# 用 `A = r - V(s)`（或 GAE）得到 advantage，Critic 本身要占一份模型的显存、
# 要单独训练、还可能因为估计不准而拖慢/带偏训练。
#
# GRPO 的想法很直接：既然要估计"这个 response 比平均水平好多少"，
# 那就不用训练一个模型来猜，而是**直接采样一组、用组内统计量**：
#
#     对同一个 prompt 采样 G 个 response: y_1, y_2, ..., y_G
#     每个 response 有一个标量 reward: r_1, r_2, ..., r_G
#     组内均值 mean(r) 就是这一组的"平均水平"（相当于 PPO 里 Critic 估计的 V(s)）
#     组内标准差 std(r) 用来做归一化，防止不同 prompt 的 reward 量纲差异影响训练
#
#     A_i = (r_i - mean(r)) / (std(r) + eps)
#
# 就这一行代码，替代了整个 Critic 模型。这是 GRPO 省显存、实现更简单的根本原因。

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class GroupAdvantageConfig:
    """组内优势计算的可调参数，用于消融实验（呼应主线项目 group_size 消融）。"""

    eps: float = 1e-6  # 防止除以 0（组内 reward 全相同时 std=0）
    normalize_std: bool = True  # 是否除以标准差；关掉则退化为"只减均值"的朴素版本


def compute_group_relative_advantage(
    rewards: torch.Tensor,
    group_size: int,
    config: GroupAdvantageConfig | None = None,
) -> torch.Tensor:
    """GRPO 的核心函数：把一维 reward 向量按组归一化为 advantage。

    Args:
        rewards: shape (batch_size * group_size,)，每个 response 的标量 reward。
            要求内存布局是"每连续 group_size 个元素属于同一个 prompt 的一组采样"，
            即 rewards = [r_00, r_01, ..., r_0(G-1), r_10, r_11, ..., r_1(G-1), ...]
        group_size: 每个 prompt 采样的 response 数量（G），即 GRPO 的 group size。
        config: 归一化配置，默认使用标准 GRPO（减均值除以标准差）。

    Returns:
        advantages: 与 rewards 形状相同的 tensor，每个元素是对应 response 的 advantage。

    Raises:
        ValueError: 当 rewards 长度不能被 group_size 整除时。
    """
    if config is None:
        config = GroupAdvantageConfig()

    if rewards.numel() % group_size != 0:
        raise ValueError(
            f"rewards 长度 ({rewards.numel()}) 必须能被 group_size ({group_size}) 整除，"
            "确认 rollout 阶段是否严格按 group_size 份采样。"
        )

    num_groups = rewards.numel() // group_size
    grouped = rewards.view(num_groups, group_size)  # (num_groups, group_size)

    group_mean = grouped.mean(dim=1, keepdim=True)  # (num_groups, 1)

    if config.normalize_std:
        # unbiased=False：分母用 G 而不是 G-1，group_size 较小（如 4）时更稳定，
        # 这也是 DeepSeekMath 原始实现的做法。
        group_std = grouped.std(dim=1, keepdim=True, unbiased=False)
        advantages = (grouped - group_mean) / (group_std + config.eps)
    else:
        advantages = grouped - group_mean

    return advantages.view(-1)


def group_reward_stats(rewards: torch.Tensor, group_size: int) -> dict[str, torch.Tensor]:
    """辅助函数：返回每组的 mean/std/max-min，用于训练时监控 reward 分布（配合 wandb 记录）。

    典型用途：如果某个 batch 里大量组的 std≈0（模型对同一个 prompt 生成的所有 response
    reward 都一样，比如全对或全错），说明这批数据的 advantage 信号很弱，
    是排查"为什么 reward 曲线不涨"的第一个检查点。
    """
    num_groups = rewards.numel() // group_size
    grouped = rewards.view(num_groups, group_size)
    return {
        "group_mean": grouped.mean(dim=1),
        "group_std": grouped.std(dim=1, unbiased=False),
        "group_max": grouped.max(dim=1).values,
        "group_min": grouped.min(dim=1).values,
        "zero_std_group_ratio": (grouped.std(dim=1, unbiased=False) < 1e-8).float().mean(),
    }
