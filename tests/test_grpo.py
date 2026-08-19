# Copyright (c) 2026
"""针对 litgpt_grpo/grpo.py 的单元测试。

grpo.py 的大部分函数（setup/main/fit/grpo_step）依赖真实的 litgpt GPT 模型、
Fabric 分布式环境和 checkpoint 文件，不适合在 CPU 单测里跑（这部分交给
scripts/prepare_data.sh + 手动小规模 GPU 冒烟测试验证，见 大纲.md v0 阶段）。

这里只测试不依赖模型权重的纯函数逻辑：decode_responses（token 过滤+解码）
和 GRPOTrainArgs 的默认值合理性。

grpo.py 本身 import 了 litgpt/lightning（[train] extra，见 pyproject.toml），
而 CI（cpu-tests.yml）出于速度考虑只安装核心依赖，不装 [train]，
所以这里用 importorskip：本地装了 [train] extra 时正常跑，CI 环境自动跳过，
不影响 "tests passing" 徽章。
"""

from __future__ import annotations

import pytest
import torch

litgpt = pytest.importorskip("litgpt", reason="grpo.py 依赖 [train] extra（litgpt/lightning），CI 环境不安装")

from litgpt_grpo.grpo import GRPOTrainArgs, decode_responses  # noqa: E402


class FakeTokenizer:
    """极简 tokenizer 桩：把每个 token id 映射为对应的单个字符（id -> chr(65+id)），
    足够验证 decode_responses 是否正确按 mask 过滤后再解码，不需要真实词表。
    """

    def decode(self, tensor: torch.Tensor) -> str:
        ids = [tensor.item()] if tensor.ndim == 0 else tensor.tolist()
        return "".join(chr(65 + i) for i in ids)


def test_decode_responses_filters_padding_before_decoding():
    tokenizer = FakeTokenizer()
    # 第一条：真实 token 是 [0, 1, 2]（对应 "ABC"），后面 2 个是 padding（id=99，不应出现在解码结果里）
    response_ids = torch.tensor(
        [
            [0, 1, 2, 99, 99],
            [3, 4, 99, 99, 99],
        ]
    )
    response_mask = torch.tensor(
        [
            [1, 1, 1, 0, 0],
            [1, 1, 0, 0, 0],
        ]
    )

    texts = decode_responses(tokenizer, response_ids, response_mask)

    assert texts == ["ABC", "DE"]


def test_decode_responses_handles_all_masked_out_row():
    """极端情况：某一行全部是 padding（理论上不应该发生，但函数不应崩溃），应返回空字符串。"""
    tokenizer = FakeTokenizer()
    response_ids = torch.tensor([[0, 1, 2]])
    response_mask = torch.tensor([[0, 0, 0]])

    texts = decode_responses(tokenizer, response_ids, response_mask)
    assert texts == [""]


def test_decode_responses_preserves_batch_order():
    tokenizer = FakeTokenizer()
    response_ids = torch.tensor([[4], [0], [2]])
    response_mask = torch.tensor([[1], [1], [1]])

    texts = decode_responses(tokenizer, response_ids, response_mask)
    assert texts == ["E", "A", "C"]


def test_grpo_train_args_defaults_are_sane_for_rl_finetuning():
    """GRPO 阶段学习率应远小于典型 SFT 学习率（通常是在已收敛模型上做微调），
    这里做一个粗略的合理性检查而不是精确数值断言，避免测试和实现细节过度耦合。
    """
    args = GRPOTrainArgs()
    assert args.learning_rate < 1e-4
    assert args.micro_batch_size > 0
    assert args.max_steps > 0
    assert args.save_interval > 0
