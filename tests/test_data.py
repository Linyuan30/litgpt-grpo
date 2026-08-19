# Copyright (c) 2026
"""针对 litgpt_grpo/data.py 的单元测试。

不依赖真实的 litgpt.Tokenizer（需要一个包含 tokenizer.json 的 checkpoint 目录），
用一个极简的 FakeTokenizer 桩对象验证 render_chat_prompt / GRPOPromptDataset /
grpo_collate_fn 的逻辑；load_examples_from_jsonl 用临时文件直接测试真实 IO 路径。
"""

from __future__ import annotations

import json

import torch

from litgpt_grpo.data import (
    GRPOExample,
    GRPOPromptDataset,
    grpo_collate_fn,
    load_examples_from_jsonl,
    render_chat_prompt,
)


class FakeTokenizer:
    """极简 tokenizer 桩：按字符切分并映射为 ord() 值，足够验证 pad/mask 逻辑，不需要真实词表。"""

    def encode(self, text: str, max_length: int = -1) -> torch.Tensor:
        ids = [ord(c) % 1000 for c in text]
        if max_length > 0:
            ids = ids[:max_length]
        return torch.tensor(ids, dtype=torch.int64)


def test_render_chat_prompt_basic_structure():
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What is 1+1?"},
    ]
    prompt = render_chat_prompt(messages)
    assert prompt.startswith("<|im_start|>system\n")
    assert "You are helpful.<|im_end|>" in prompt
    assert "<|im_start|>user\nWhat is 1+1?<|im_end|>" in prompt
    # 必须以 assistant 起始标记结尾，模型从这里开始生成
    assert prompt.endswith("<|im_start|>assistant\n")


def test_load_examples_from_jsonl_verl_schema(tmp_path):
    data = {
        "data_source": "gsm8k",
        "prompt": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "question?"},
        ],
        "reward_model": {"ground_truth": "42", "style": "rule"},
        "extra_info": {"index": 0},
    }
    file_path = tmp_path / "data.jsonl"
    file_path.write_text(json.dumps(data) + "\n", encoding="utf-8")

    examples = load_examples_from_jsonl(file_path)
    assert len(examples) == 1
    example = examples[0]
    assert isinstance(example, GRPOExample)
    assert example.ground_truth == "42"
    assert example.data_source == "gsm8k"
    assert len(example.prompt_messages) == 2


def test_load_examples_from_jsonl_sft_coldstart_schema(tmp_path):
    """兼容主线 SFT 冷启动数据格式：从 assistant 消息里的 <answer> 抽取 ground_truth，
    并丢弃 assistant 消息本身（GRPO 阶段的 response 由训练时实时采样，不使用预先写好的答案）。
    """
    data = {
        "data_source": "gsm8k",
        "index": 0,
        "messages": [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": "How many?"},
            {"role": "assistant", "content": "<think>reasoning</think>\n<answer>16</answer>"},
        ],
    }
    file_path = tmp_path / "sft_coldstart.jsonl"
    file_path.write_text(json.dumps(data) + "\n", encoding="utf-8")

    examples = load_examples_from_jsonl(file_path)
    assert len(examples) == 1
    example = examples[0]
    assert example.ground_truth == "16"
    # prompt 只保留 system/user，不包含 assistant
    roles = [m["role"] for m in example.prompt_messages]
    assert roles == ["system", "user"]


def test_grpo_prompt_dataset_returns_expected_fields():
    examples = [
        GRPOExample(
            prompt_messages=[{"role": "user", "content": "2+2=?"}],
            ground_truth="4",
            data_source="gsm8k",
        )
    ]
    dataset = GRPOPromptDataset(examples, tokenizer=FakeTokenizer(), max_prompt_length=100)
    assert len(dataset) == 1

    item = dataset[0]
    assert "prompt_ids" in item
    assert item["ground_truth"] == "4"
    assert item["data_source"] == "gsm8k"
    assert torch.is_tensor(item["prompt_ids"])


def test_grpo_collate_fn_left_pads_and_builds_attention_mask():
    samples = [
        {
            "prompt_ids": torch.tensor([1, 2, 3]),
            "prompt_text": "abc",
            "ground_truth": "x",
            "data_source": "gsm8k",
        },
        {
            "prompt_ids": torch.tensor([9]),
            "prompt_text": "z",
            "ground_truth": "y",
            "data_source": "math",
        },
    ]
    batch = grpo_collate_fn(samples, pad_id=0)

    assert batch["prompt_ids"].shape == (2, 3)
    # 第二条样本只有 1 个真实 token，应左侧 padding 2 个 0
    torch.testing.assert_close(batch["prompt_ids"][1], torch.tensor([0, 0, 9]))
    torch.testing.assert_close(batch["attention_mask"][1], torch.tensor([0, 0, 1]))
    # 第一条样本长度正好等于 max_len，全部是真实 token
    torch.testing.assert_close(batch["attention_mask"][0], torch.tensor([1, 1, 1]))
    assert batch["ground_truths"] == ["x", "y"]
    assert batch["data_sources"] == ["gsm8k", "math"]


def test_grpo_collate_fn_last_token_aligned_across_batch():
    """验证左 padding 后，所有样本的最后一个真实 token 都对齐在同一列（batch 生成的前提）。"""
    samples = [
        {"prompt_ids": torch.tensor([1, 2]), "prompt_text": "", "ground_truth": "", "data_source": ""},
        {"prompt_ids": torch.tensor([5, 6, 7, 8]), "prompt_text": "", "ground_truth": "", "data_source": ""},
    ]
    batch = grpo_collate_fn(samples, pad_id=0)
    assert batch["prompt_ids"][0, -1].item() == 2
    assert batch["prompt_ids"][1, -1].item() == 8
