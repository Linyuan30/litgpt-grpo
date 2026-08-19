# Copyright (c) 2026
"""针对 litgpt_grpo/loss.py 的单元测试。

覆盖：masked_mean 的 padding 处理、KL 估计的数学性质（low_var_kl 恒非负）、
policy gradient loss 的 clip 行为、以及 compute_log_probs 的对齐正确性。
"""

from __future__ import annotations

import torch

from litgpt_grpo.loss import (
    GRPOLossConfig,
    approx_kl_divergence,
    compute_log_probs,
    grpo_loss,
    masked_mean,
    policy_gradient_loss,
)


def test_masked_mean_ignores_padding():
    values = torch.tensor([[1.0, 1.0, 100.0], [2.0, 100.0, 100.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    result = masked_mean(values, mask, dim=-1)
    torch.testing.assert_close(result, torch.tensor([1.0, 2.0]))


def test_masked_mean_global_scalar():
    values = torch.tensor([1.0, 2.0, 3.0, 100.0])
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0])
    result = masked_mean(values, mask)
    assert result.item() == 2.0


def test_low_var_kl_is_nonnegative_and_zero_when_equal():
    # 当 log_probs == ref_log_probs 时（两个策略完全相同），KL 应恰好为 0
    log_probs = torch.randn(4, 6)
    ref_log_probs = log_probs.clone()
    kl = approx_kl_divergence(log_probs, ref_log_probs, kl_type="low_var_kl")
    torch.testing.assert_close(kl, torch.zeros_like(kl), atol=1e-6, rtol=1e-6)


def test_low_var_kl_nonnegative_when_policies_differ():
    torch.manual_seed(0)
    log_probs = torch.randn(4, 6) * 0.1
    ref_log_probs = torch.randn(4, 6) * 0.1
    kl = approx_kl_divergence(log_probs, ref_log_probs, kl_type="low_var_kl")
    # low_var_kl（k3 估计）数学上恒 >= 0，这是它相比朴素 k1 估计的核心优势
    assert torch.all(kl >= -1e-6)


def test_k1_kl_can_be_negative():
    log_probs = torch.tensor([[0.0, -1.0]])
    ref_log_probs = torch.tensor([[-1.0, 0.0]])
    kl_k1 = approx_kl_divergence(log_probs, ref_log_probs, kl_type="k1")
    # k1 估计 = -(ref_log_probs - log_probs)，可能为负，这里验证其行为符合定义（不做非负性断言）
    expected = -(ref_log_probs - log_probs)
    torch.testing.assert_close(kl_k1, expected)


def test_policy_gradient_loss_zero_when_ratio_one_and_advantage_zero():
    batch, seq_len = 2, 5
    log_probs = torch.zeros(batch, seq_len)
    old_log_probs = torch.zeros(batch, seq_len)  # ratio = 1
    advantages = torch.zeros(batch)
    mask = torch.ones(batch, seq_len)
    loss = policy_gradient_loss(log_probs, old_log_probs, advantages, mask, clip_ratio=0.2)
    assert loss.item() == 0.0


def test_policy_gradient_loss_positive_advantage_decreases_loss_as_prob_increases():
    """直觉检验：正 advantage 时，提高该 response 的概率（log_probs 变大）应该降低 loss
    （即让目标函数变大），这是 policy gradient 应有的方向性。
    """
    old_log_probs = torch.zeros(1, 3)
    advantages = torch.tensor([1.0])
    mask = torch.ones(1, 3)

    log_probs_low = torch.full((1, 3), -0.05)  # ratio 略 < 1
    log_probs_high = torch.full((1, 3), 0.05)  # ratio 略 > 1（未触发 clip，因为 clip_ratio=0.2）

    loss_low = policy_gradient_loss(log_probs_low, old_log_probs, advantages, mask, clip_ratio=0.2)
    loss_high = policy_gradient_loss(log_probs_high, old_log_probs, advantages, mask, clip_ratio=0.2)

    # advantage 为正时，概率提高 -> objective 变大 -> loss（取负后）应变小
    assert loss_high.item() < loss_low.item()


def test_policy_gradient_loss_clipping_bounds_update():
    """ratio 超出 [1-clip, 1+clip] 时，clip 应生效，使 loss 不再随 ratio 继续增大而无限降低。"""
    old_log_probs = torch.zeros(1, 1)
    advantages = torch.tensor([1.0])
    mask = torch.ones(1, 1)
    clip_ratio = 0.2

    # ratio 分别为恰好在 clip 边界、和远超 clip 边界
    log_probs_at_bound = torch.log(torch.tensor([[1.2]]))  # ratio = 1.2，恰好在边界
    log_probs_beyond_bound = torch.log(torch.tensor([[2.0]]))  # ratio = 2.0，远超边界

    loss_at_bound = policy_gradient_loss(log_probs_at_bound, old_log_probs, advantages, mask, clip_ratio)
    loss_beyond_bound = policy_gradient_loss(log_probs_beyond_bound, old_log_probs, advantages, mask, clip_ratio)

    # clip 生效后，ratio 继续增大不应再降低 loss（两者应相等，因为 surrogate2 在 clip 区间外是常数）
    torch.testing.assert_close(loss_at_bound, loss_beyond_bound, atol=1e-5, rtol=1e-5)


def test_grpo_loss_returns_metrics_dict_with_expected_keys():
    batch, seq_len = 2, 4
    log_probs = torch.randn(batch, seq_len) * 0.01
    old_log_probs = torch.randn(batch, seq_len) * 0.01
    ref_log_probs = torch.randn(batch, seq_len) * 0.01
    advantages = torch.tensor([1.0, -1.0])
    mask = torch.ones(batch, seq_len)

    total_loss, metrics = grpo_loss(log_probs, old_log_probs, ref_log_probs, advantages, mask)

    assert torch.is_tensor(total_loss)
    assert total_loss.ndim == 0  # 标量
    for key in ("loss/total", "loss/pg", "loss/kl", "loss/clip_frac"):
        assert key in metrics


def test_grpo_loss_respects_kl_coef():
    """kl_coef 越大，总 loss 中 KL 项的权重越大，这里验证两个不同 kl_coef 下 total_loss 的差异
    确实等于 kl_coef 差值 * kl_loss（数值可加性检验）。
    """
    torch.manual_seed(1)
    batch, seq_len = 2, 4
    log_probs = torch.randn(batch, seq_len) * 0.1
    old_log_probs = log_probs.clone()
    ref_log_probs = torch.randn(batch, seq_len) * 0.1
    advantages = torch.tensor([0.5, -0.5])
    mask = torch.ones(batch, seq_len)

    loss_small_kl, metrics_small = grpo_loss(
        log_probs, old_log_probs, ref_log_probs, advantages, mask, config=GRPOLossConfig(kl_coef=0.001)
    )
    loss_large_kl, metrics_large = grpo_loss(
        log_probs, old_log_probs, ref_log_probs, advantages, mask, config=GRPOLossConfig(kl_coef=1.0)
    )

    # pg_loss 部分应完全一致（kl_coef 不影响 policy gradient 部分）
    torch.testing.assert_close(metrics_small["loss/pg"], metrics_large["loss/pg"])
    # 两者 total_loss 的差异应等于 kl 系数差值乘以 kl 散度
    expected_diff = (1.0 - 0.001) * metrics_small["loss/kl"]
    actual_diff = loss_large_kl - loss_small_kl
    torch.testing.assert_close(actual_diff, expected_diff, atol=1e-5, rtol=1e-4)


def test_compute_log_probs_alignment():
    """验证 compute_log_probs 的 next-token 对齐方式：logits[:, t] 预测 tokens[:, t+1]。"""
    vocab_size = 5
    tokens = torch.tensor([[0, 1, 2]])  # seq_len=3

    # 构造 logits，使得每一步都以概率 1 精确预测正确的下一个 token
    logits = torch.full((1, 3, vocab_size), -1e9)
    logits[0, 0, 1] = 1e9  # 预测 tokens[1] == 1
    logits[0, 1, 2] = 1e9  # 预测 tokens[2] == 2
    # logits[0, 2, :] 无所谓，因为没有 tokens[3] 可对齐

    log_probs = compute_log_probs(logits, tokens)
    assert log_probs.shape == (1, 2)
    # 由于用了极端的 logit 值制造近似 one-hot 分布，log_prob 应接近 0（概率接近 1）
    assert torch.all(log_probs > -1e-3)
