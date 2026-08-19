# Copyright (c) 2026
#
# GRPO 训练数据加载。
#
# 和 SFT 数据不同，GRPO 训练不需要预先写好的 response ——response 是训练时
# 由当前策略模型实时 rollout 采样出来的（见 rollout.py）。所以这里只需要两样东西：
#   1. prompt：喂给模型生成 response 用
#   2. ground_truth：喂给 reward.py 打分用
#
# 数据格式直接复用主线项目 `train/data/processed/{gsm8k,math}/*.parquet` 的 schema
# （即 verl 训练用的标准格式），字段包括：
#   - prompt: list[dict]，chat messages（system/user 角色）
#   - reward_model.ground_truth: str，标准答案
# 见 train/data/processed/gsm8k/train_example.json 的示例。
#
# 本文件不引入 litgpt.data.DataModule 的完整体系（那是为 SFT/pretrain 的
# input_ids+labels 场景设计的，字段语义不匹配 GRPO），而是提供一个更轻量的
# Dataset + collate_fn，接口风格上仍然向 litgpt 靠拢（tokenizer 用 litgpt.Tokenizer）。

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

try:
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover - 仅在读取 parquet 时才需要，纯 jsonl 场景可以不装
    pq = None


@dataclass
class GRPOExample:
    """单条 GRPO 训练样本：一个 prompt + 一个标准答案。"""

    prompt_messages: list[dict[str, str]]
    ground_truth: str
    data_source: str = "unknown"
    extra_info: dict[str, Any] = field(default_factory=dict)


def render_chat_prompt(messages: list[dict[str, str]]) -> str:
    """把 chat messages 列表渲染成一个纯文本 prompt 字符串，供 litgpt.Tokenizer.encode() 使用。

    litgpt.Tokenizer 只接受纯字符串（没有 HF `apply_chat_template` 那一套），
    所以这里手写一个轻量的 ChatML 风格模板（Qwen 系列模型使用的格式），
    不额外引入 `transformers` 依赖，保持本项目"只依赖 litgpt + torch"的定位。

    格式：
        <|im_start|>system
        {system content}<|im_end|>
        <|im_start|>user
        {user content}<|im_end|>
        <|im_start|>assistant
        （模型从这里开始生成 response）
    """
    parts = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def load_examples_from_parquet(path: str | Path) -> list[GRPOExample]:
    """加载主线项目产出的 parquet 格式数据（train/data/processed/{gsm8k,math}/*.parquet）。"""
    if pq is None:
        raise ImportError("读取 parquet 需要安装 pyarrow：pip install pyarrow")

    table = pq.read_table(str(path))
    rows = table.to_pylist()

    examples = []
    for row in rows:
        reward_model = row.get("reward_model") or {}
        examples.append(
            GRPOExample(
                prompt_messages=row["prompt"],
                ground_truth=str(reward_model.get("ground_truth")),
                data_source=row.get("data_source", "unknown"),
                extra_info=row.get("extra_info") or {},
            )
        )
    return examples


def load_examples_from_jsonl(path: str | Path) -> list[GRPOExample]:
    """加载 jsonl 格式数据，schema 与 parquet 版本一致（每行一个 json 对象）。

    用于本地小规模调试（无需装 pyarrow），或从 SFT 冷启动数据
    （train/data/processed/gsm8k_sft_coldstart.jsonl）改造出 GRPO prompt 集：
    只取其中的 system+user 消息作为 prompt，丢弃 assistant 消息（因为 GRPO
    阶段的 response 是训练时实时采样的，不需要预先写好的答案）。
    """
    import json

    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)

            if "messages" in row:
                # 兼容 SFT 冷启动数据格式：只取 system/user 消息作为 prompt，
                # 从 assistant 消息里的 <answer>...</answer> 抽取 ground_truth。
                prompt_messages = [m for m in row["messages"] if m["role"] in ("system", "user")]
                assistant_msg = next((m["content"] for m in row["messages"] if m["role"] == "assistant"), "")
                from litgpt_grpo.reward import check_format

                ground_truth = check_format(assistant_msg).answer_text or ""
            else:
                # verl 标准 parquet-equivalent schema
                reward_model = row.get("reward_model") or {}
                prompt_messages = row["prompt"]
                ground_truth = str(reward_model.get("ground_truth"))

            examples.append(
                GRPOExample(
                    prompt_messages=prompt_messages,
                    ground_truth=ground_truth,
                    data_source=row.get("data_source", "unknown"),
                    extra_info=row.get("extra_info") or {"index": row.get("index")},
                )
            )
    return examples


def load_examples(path: str | Path) -> list[GRPOExample]:
    """根据文件后缀自动选择 parquet / jsonl 加载器。"""
    path = Path(path)
    if path.suffix == ".parquet":
        return load_examples_from_parquet(path)
    if path.suffix in (".jsonl", ".json"):
        return load_examples_from_jsonl(path)
    raise ValueError(f"不支持的数据文件格式: {path.suffix}，仅支持 .parquet / .jsonl")


class GRPOPromptDataset(Dataset):
    """GRPO 训练用的 prompt 数据集：__getitem__ 返回已 tokenize 的 prompt + 原始 ground_truth。

    注意：这里不对 response 做任何处理（因为还没生成），tokenize 只针对 prompt 部分。
    """

    def __init__(self, examples: list[GRPOExample], tokenizer, max_prompt_length: int = 512) -> None:
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        example = self.examples[idx]
        prompt_text = render_chat_prompt(example.prompt_messages)
        prompt_ids = self.tokenizer.encode(prompt_text, max_length=self.max_prompt_length)
        return {
            "prompt_ids": prompt_ids,
            "prompt_text": prompt_text,
            "ground_truth": example.ground_truth,
            "data_source": example.data_source,
        }


def grpo_collate_fn(samples: list[dict[str, Any]], pad_id: int = 0) -> dict[str, Any]:
    """把一个 batch 的 prompt 左侧 padding 对齐（rollout 生成时需要等长的 prompt batch）。

    用左 padding（而不是 SFT 常用的右 padding）：生成任务里 padding 放在左边，
    可以保证 batch 内所有 prompt 的最后一个真实 token 都对齐在同一列，
    下一步生成的起点一致，这是自回归生成 batch 化的标准做法。
    """
    prompt_ids_list = [s["prompt_ids"] for s in samples]
    max_len = max(len(p) for p in prompt_ids_list)

    padded_prompts = torch.full((len(samples), max_len), pad_id, dtype=torch.int64)
    attention_mask = torch.zeros((len(samples), max_len), dtype=torch.int64)
    for i, prompt_ids in enumerate(prompt_ids_list):
        length = len(prompt_ids)
        padded_prompts[i, max_len - length :] = prompt_ids
        attention_mask[i, max_len - length :] = 1

    return {
        "prompt_ids": padded_prompts,
        "attention_mask": attention_mask,
        "prompt_texts": [s["prompt_text"] for s in samples],
        "ground_truths": [s["ground_truth"] for s in samples],
        "data_sources": [s["data_source"] for s in samples],
    }
