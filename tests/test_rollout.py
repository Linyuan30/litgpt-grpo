# Copyright (c) 2026
"""针对 litgpt_grpo/rollout.py 的单元测试。

generate_batch 依赖真实 litgpt.model.GPT（需要 KV cache 等基础设施），
这里用一个极简的 FakeGPT 桩模拟"总是预测固定 token 序列"的行为，
验证批量生成循环的终止逻辑（遇 eos 提前停止、其余位置正确 padding）是否正确，
而不依赖真实模型权重。
"""

from __future__ import annotations

import torch

from litgpt_grpo.rollout import (
    RolloutConfig,
    _sample_with_log_prob,
    generate_batch,
    repeat_for_group,
    repeat_list_for_group,
    score_responses,
)


class FakeGPT:
    """极简 GPT 桩：忽略输入内容，固定预测词表中 index=EOS_ID 的 token 具有最高概率，
    用于验证 generate_batch 的循环控制逻辑（而不是真实语言建模能力）。

    通过 `force_token_sequence` 可以让不同 batch 位置在不同 step 生成不同 token，
    模拟"提前遇到 eos 的样本应停止更新，其它样本继续生成"的场景。

    同时记录每次调用时 input_pos 的 shape，用于回归测试
    `input_pos.shape[-1] == idx.shape[1]` 这条 litgpt.model.GPT.forward 的硬性约束
    （历史上 rollout.py 在 decode 阶段错误地传了 shape=(batch_size,) 的 input_pos，
    真实模型会在 batched_index_select 处报错，但这个假桩如果不显式校验就无法发现）。
    """

    VOCAB_SIZE = 10
    EOS_ID = 9

    def __init__(self, force_eos_at_step: dict[int, int] | None = None):
        # force_eos_at_step: {batch_idx: step_idx}，指定某个 batch 位置在第几步生成 eos
        self.force_eos_at_step = force_eos_at_step or {}
        self._step_counter = 0
        self.input_pos_shapes: list[torch.Size] = []

    def __call__(self, idx: torch.Tensor, input_pos: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = idx.shape
        # 模拟 litgpt.model.GPT.forward 的硬性约束：input_pos 最后一维必须等于序列长度 T，
        # 而不是 batch_size（两者在 group_size > 1 时数值不同，容易被误传）。
        assert input_pos.shape[-1] == seq_len, (
            f"input_pos.shape[-1] = {input_pos.shape[-1]} != {seq_len} = idx.shape[1]，"
            "必须相同（对齐 litgpt.model.GPT.forward 的真实约束）"
        )
        self.input_pos_shapes.append(input_pos.shape)

        logits = torch.full((batch_size, seq_len, self.VOCAB_SIZE), -10.0)

        for b in range(batch_size):
            eos_step = self.force_eos_at_step.get(b)
            # 每次调用推进一步（prefill 算作 step -1，不触发 eos）
            if eos_step is not None and self._step_counter == eos_step:
                logits[b, -1, self.EOS_ID] = 10.0  # 让 eos 概率接近 1
            else:
                logits[b, -1, 0] = 10.0  # 否则总是生成 token 0
        self._step_counter += 1
        return logits


def test_sample_with_log_prob_greedy_like_with_low_temperature():
    logits = torch.tensor([[0.0, 10.0, 0.0]])
    config = RolloutConfig(temperature=0.01)
    token, log_prob = _sample_with_log_prob(logits, config)
    assert token.item() == 1  # 温度很低时几乎必然采样到最大 logit 对应的 token
    # 温度极低时被采样 token 的概率趋近 1，log-prob 数值上会下溢到 0；
    # 用一个正常温度的例子验证 log-prob 恒 <= 0 这条数学性质。
    assert log_prob.item() <= 0
    _, log_prob_normal_temp = _sample_with_log_prob(logits, RolloutConfig(temperature=1.0))
    assert log_prob_normal_temp.item() < 0


def test_sample_with_log_prob_top_k_restricts_choices():
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]])
    config = RolloutConfig(temperature=1.0, top_k=2)
    # 多次采样，结果应该只落在 top_k=2（即 index 0 或 1）之内
    for _ in range(20):
        token, _ = _sample_with_log_prob(logits, config)
        assert token.item() in (0, 1)


def test_repeat_for_group_interleaves_correctly():
    tensor = torch.tensor([[1, 2], [3, 4]])
    result = repeat_for_group(tensor, group_size=3)
    assert result.shape == (6, 2)
    # 同一个 prompt 应该连续重复（而不是整体平铺两遍），这是 advantage.py 组内归一化要求的内存布局
    torch.testing.assert_close(result[0:3], torch.tensor([[1, 2], [1, 2], [1, 2]]))
    torch.testing.assert_close(result[3:6], torch.tensor([[3, 4], [3, 4], [3, 4]]))


def test_repeat_list_for_group():
    items = ["a", "b"]
    result = repeat_list_for_group(items, group_size=2)
    assert result == ["a", "a", "b", "b"]


def test_score_responses_returns_tensor_matching_reward_logic():
    response_texts = [
        "<think>1+1=2</think><answer>2</answer>",
        "<think>wrong</think><answer>3</answer>",
    ]
    ground_truths = ["2", "2"]
    rewards = score_responses(response_texts, ground_truths)
    assert rewards.shape == (2,)
    assert rewards[0].item() > rewards[1].item()  # 正确答案的 reward 应该更高


def test_generate_batch_stops_early_on_eos_and_pads_correctly():
    """验证：某个 batch 位置提前生成 eos 后，response_mask 后续位置应为 0，
    response_tokens 后续位置应为 pad_id，且不再更新 log_prob。
    """
    model = FakeGPT(force_eos_at_step={0: 1})  # batch 0 在第 2 步（index=1）生成 eos，batch 1 一直不生成 eos
    prompt_ids = torch.zeros((2, 3), dtype=torch.int64)  # 2 条 prompt，长度为 3（左 padding 后的假设）
    config = RolloutConfig(group_size=1, max_new_tokens=4, temperature=1.0)

    response_tokens, response_mask, response_log_probs = generate_batch(
        model, prompt_ids, config, eos_id=FakeGPT.EOS_ID, pad_id=0
    )

    assert response_tokens.shape == (2, 4)
    assert response_mask.shape == (2, 4)

    # batch 0：在 step=1 生成 eos（token id=9），之后（step 2,3）应该是 pad + mask=0
    assert response_mask[0, 0].item() == 1
    assert response_mask[0, 1].item() == 1  # eos 本身仍然算作真实生成的 token
    assert response_mask[0, 2].item() == 0
    assert response_mask[0, 3].item() == 0
    assert response_tokens[0, 2].item() == 0  # pad_id
    assert response_tokens[0, 3].item() == 0

    # batch 1：从未生成 eos，应该全部 mask=1
    assert torch.all(response_mask[1] == 1)


def test_generate_batch_input_pos_shape_matches_seq_len_not_batch_size():
    """回归测试：decode 阶段每次调用模型时，input_pos 的形状必须是 (1,)
    （单步解码时序列长度 T=1），而不是 (batch_size,)。

    这两者在 group_size > 1（batch_size != 1）时数值不同，是一个真实出现过的 bug：
    之前的实现用 torch.full((batch_size,), cur_pos, ...) 构造 input_pos，
    在真实 litgpt.model.GPT.forward 里会因为 input_pos.shape[-1] != T 而报错。
    """
    batch_size = 4  # 模拟 micro_batch=2 * group_size=2 展开后的场景
    model = FakeGPT()
    prompt_ids = torch.zeros((batch_size, 3), dtype=torch.int64)
    config = RolloutConfig(group_size=1, max_new_tokens=3, temperature=1.0)

    generate_batch(model, prompt_ids, config, eos_id=None, pad_id=0)

    # 第一次调用是 prefill：input_pos 形状应为 (prompt_len,) = (3,)
    assert model.input_pos_shapes[0] == torch.Size([3])
    # 后续调用都是单步 decode：input_pos 形状应为 (1,)，绝不能等于 batch_size（4）
    for shape in model.input_pos_shapes[1:]:
        assert shape == torch.Size([1])
        assert shape[-1] != batch_size
