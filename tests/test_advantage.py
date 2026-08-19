# Copyright (c) 2026
"""针对 litgpt_grpo/advantage.py 的单元测试。

覆盖 GRPO 组内归一化的核心边界情况，见 大纲.md 中 tests/test_advantage.py 的设计说明：
全同分数（std=0）、单样本组、group_size 不整除等。
"""

from __future__ import annotations

import math

import pytest
import torch

from litgpt_grpo.advantage import (
    GroupAdvantageConfig,
    compute_group_relative_advantage,
    group_reward_stats,
)


def test_basic_two_groups():
    """两组，每组 4 个样本，验证组内均值/标准差归一化的数值正确性。"""
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    advantages = compute_group_relative_advantage(rewards, group_size=4)

    assert advantages.shape == rewards.shape

    # 第一组 [1, 0, 1, 0]：mean=0.5, std=0.5 -> advantages = [1, -1, 1, -1]
    expected_group0 = torch.tensor([1.0, -1.0, 1.0, -1.0])
    torch.testing.assert_close(advantages[:4], expected_group0, atol=1e-3, rtol=1e-3)

    # 第二组全部为 1，reward 全同，std=0，advantage 应该在 eps 保护下趋近于 0，而不是 NaN/Inf
    assert torch.all(torch.isfinite(advantages[4:]))
    torch.testing.assert_close(advantages[4:], torch.zeros(4), atol=1e-2, rtol=1e-2)


def test_zero_std_group_does_not_produce_nan():
    """组内 reward 全相同（std=0）是数学任务上常见的场景（一组题全对或全错），
    这是 GRPO 实践中最容易踩的坑：如果不加 eps 保护，会直接除以 0 产生 NaN，
    导致整个训练 loss 变成 NaN 而且很难第一时间定位原因。
    """
    rewards = torch.full((8,), 1.0)
    advantages = compute_group_relative_advantage(rewards, group_size=8)
    assert torch.all(torch.isfinite(advantages))
    assert torch.allclose(advantages, torch.zeros_like(advantages), atol=1e-2)


def test_single_sample_group():
    """group_size=1 时（退化为不做组内比较），std 恒为 0，advantage 应恒为 0（在 eps 保护下）。"""
    rewards = torch.tensor([0.3, 0.9, -1.0])
    advantages = compute_group_relative_advantage(rewards, group_size=1)
    assert torch.all(torch.isfinite(advantages))
    assert torch.allclose(advantages, torch.zeros_like(advantages), atol=1e-2)


def test_group_size_not_divisible_raises():
    """rewards 长度不能被 group_size 整除时，说明 rollout 阶段采样数量有误，应尽早报错而不是静默截断。"""
    rewards = torch.tensor([1.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        compute_group_relative_advantage(rewards, group_size=2)


def test_normalize_std_false_only_subtracts_mean():
    """config.normalize_std=False 时退化为朴素版本：只减均值，不除标准差。"""
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
    config = GroupAdvantageConfig(normalize_std=False)
    advantages = compute_group_relative_advantage(rewards, group_size=4, config=config)
    expected = torch.tensor([0.5, -0.5, 0.5, -0.5])
    torch.testing.assert_close(advantages, expected, atol=1e-6, rtol=1e-6)


def test_group_reward_stats_shapes_and_values():
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    stats = group_reward_stats(rewards, group_size=4)

    assert stats["group_mean"].shape == (2,)
    torch.testing.assert_close(stats["group_mean"], torch.tensor([0.5, 1.0]))
    torch.testing.assert_close(stats["group_max"], torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(stats["group_min"], torch.tensor([0.0, 1.0]))

    # 第二组 std=0，应被计入 zero_std_group_ratio
    assert math.isclose(stats["zero_std_group_ratio"].item(), 0.5, abs_tol=1e-6)
