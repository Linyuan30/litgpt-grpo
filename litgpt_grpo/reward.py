# Copyright (c) 2026
#
# 基于规则的可验证 reward 函数（数学推理任务）。
#
# 本文件移植自主线项目 `train/reward/rule_reward.py`，逻辑完全一致，
# 仅去掉了 veRL 专属的 `compute_score(data_source, ...)` 签名包装，
# 换成本项目 rollout/advantage 模块直接调用的轻量接口。
# 如果后续两边的 reward 逻辑出现分叉，以主线项目为准同步过来。
#
# 设计目标（对应 litgpt-grpo/大纲.md 1.3节 「与主线项目的资产复用」）：
#   1. 正确性 reward：从模型输出的 <answer>...</answer> 中提取最终答案，
#      与标准答案做规范化匹配（数值、分数、根号等 LaTeX 表达式的等价判断）
#   2. 格式 reward：是否严格符合 `<think>...</think><answer>...</answer>` 格式
#   3. 两者加权组合成最终 reward，权重可配置，便于做消融实验

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# --------------------------------------------------------------------------
# 1. 输出格式定义
# --------------------------------------------------------------------------

THINK_ANSWER_PATTERN = re.compile(
    r"^\s*<think>(?P<think>(?:(?!</think>).)*?)</think>\s*"
    r"<answer>(?P<answer>(?:(?!</answer>).)*?)</answer>\s*$",
    re.DOTALL,
)

# 宽松模式：只要求同时出现一对 <think>...</think> 和 <answer>...</answer>，
# 不强制要求二者之间没有多余文本、也不强制在字符串首尾。
# 用于在严格格式不满足时，仍然尝试抽取答案计算“是否算对了但格式不对”，
# 便于做 reward hacking / 格式合规率分析。
LOOSE_ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
LOOSE_THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)


@dataclass
class FormatCheckResult:
    strict_ok: bool  # 是否严格符合 <think>...</think><answer>...</answer> 完整格式
    has_think: bool  # 是否存在 <think>...</think>
    has_answer: bool  # 是否存在 <answer>...</answer>
    answer_text: Optional[str]  # 抽取出的 answer 内容（宽松抽取，取最后一个 <answer> 块）


def check_format(solution_str: str) -> FormatCheckResult:
    """检查模型输出是否符合 <think>/<answer> 格式，并抽取 answer 内容。"""
    strict_match = THINK_ANSWER_PATTERN.match(solution_str.strip())
    if strict_match is not None:
        return FormatCheckResult(
            strict_ok=True,
            has_think=True,
            has_answer=True,
            answer_text=strict_match.group("answer").strip(),
        )

    think_matches = LOOSE_THINK_PATTERN.findall(solution_str)
    answer_matches = LOOSE_ANSWER_PATTERN.findall(solution_str)

    return FormatCheckResult(
        strict_ok=False,
        has_think=len(think_matches) > 0,
        has_answer=len(answer_matches) > 0,
        answer_text=answer_matches[-1].strip() if answer_matches else None,
    )


# --------------------------------------------------------------------------
# 2. 答案规范化与等价判断（数值 / 分数 / 根号等 LaTeX 表达式）
#    复用 MATH 数据集评测的经典规范化规则（Hendrycks MATH / lm-evaluation-harness）
# --------------------------------------------------------------------------


def _remove_boxed(s: str) -> str:
    """去掉 \\boxed{...} 或 \\boxed ... 包裹，取内部内容。"""
    if "\\boxed " in s:
        left = "\\boxed "
        return s[len(left):] if s.startswith(left) else s
    left = "\\boxed{"
    if s.startswith(left) and s.endswith("}"):
        return s[len(left):-1]
    return s


def _last_boxed_only_string(string: str) -> Optional[str]:
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    return None if right_brace_idx is None else string[idx: right_brace_idx + 1]


def _fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        for substr in substrs[1:]:
            new_str += "\\frac"
            if substr and substr[0] == "{":
                new_str += substr
            else:
                if len(substr) < 2:
                    return string
                a, b = substr[0], substr[1]
                if b != "{":
                    post = substr[2:]
                    new_str += "{" + a + "}{" + b + "}" + post
                else:
                    post = substr[2:]
                    new_str += "{" + a + "}" + b + post
    return new_str


def _fix_a_slash_b(string: str) -> str:
    parts = string.split("/")
    if len(parts) != 2:
        return string
    a, b = parts
    try:
        a_int, b_int = int(a), int(b)
        if string == f"{a_int}/{b_int}":
            return f"\\frac{{{a_int}}}{{{b_int}}}"
        return string
    except ValueError:
        return string


def _fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if not split or split[0] != "{":
            a = split[0] if split else ""
            new_string += "\\sqrt{" + a + "}" + split[1:]
        else:
            new_string += "\\sqrt" + split
    return new_string


def normalize_answer(raw: str) -> str:
    """把数学答案字符串规范化，用于做等价字符串比较。

    覆盖：LaTeX \\boxed 包裹、单位/多余文字、frac/sqrt 简写、空格、逗号分隔的千分位等。
    """
    if raw is None:
        return ""
    string = raw.strip()

    # 如果整体是 \boxed{...}，先拆箱
    boxed = _last_boxed_only_string(string)
    if boxed is not None:
        string = _remove_boxed(boxed)

    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("^{\\circ}", "").replace("^\\circ", "")
    string = string.replace("\\$", "").replace("$", "")
    string = string.replace("\\%", "").replace("%", "")
    string = string.replace(",", "")  # 千分位逗号 / MATH answer 中的分隔逗号

    if "\\text{ " in string:
        string = string.split("\\text{ ")[0]

    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if string.startswith("."):
        string = "0" + string

    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]

    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)

    if string == "0.5":
        string = "\\frac{1}{2}"

    string = _fix_a_slash_b(string)

    return string.strip()


def _try_numeric_equal(a: str, b: str, atol: float = 1e-4) -> Optional[bool]:
    """尝试把两个字符串都解析为浮点数进行数值比较，失败返回 None。"""
    try:
        fa = float(a)
        fb = float(b)
        return abs(fa - fb) <= atol * max(1.0, abs(fb))
    except (TypeError, ValueError):
        return None


def is_equivalent(pred: str, ground_truth: str) -> bool:
    """判断预测答案与标准答案是否等价（数学意义下）。"""
    if pred is None or ground_truth is None:
        return False

    norm_pred = normalize_answer(pred)
    norm_gt = normalize_answer(ground_truth)

    if norm_pred == norm_gt:
        return True

    # 数值等价兜底（如 "0.5" vs "1/2" 归一化后不同字符串，但数值相等；
    # 或者小数位数、正负号书写差异等）
    numeric_result = _try_numeric_equal(
        norm_pred.replace("\\frac", "").replace("{", "").replace("}", ""),
        norm_gt.replace("\\frac", "").replace("{", "").replace("}", ""),
    )
    if numeric_result is True:
        return True

    return False


# --------------------------------------------------------------------------
# 3. Reward 组合：正确性 + 格式
# --------------------------------------------------------------------------


@dataclass
class RewardResult:
    score: float  # 最终加权 reward
    correct: bool  # 答案是否正确
    format_ok: bool  # 是否严格符合输出格式
    extracted_answer: Optional[str]  # 抽取出的答案文本


class RuleReward:
    """规则 reward：正确性 reward + 格式 reward 加权组合。

    Args:
        correct_score: 答案正确时的基础得分
        wrong_score: 答案错误（但格式正确）时的得分
        format_bonus: 格式合规的额外加分（叠加在正确性得分之上）
        format_penalty: 格式不合规时的惩罚（叠加/扣减）
        no_answer_score: 完全提取不到 answer 时的得分（一般为最低分，防止空输出蒙混）
    """

    def __init__(
        self,
        correct_score: float = 1.0,
        wrong_score: float = 0.0,
        format_bonus: float = 0.1,
        format_penalty: float = -0.1,
        no_answer_score: float = -1.0,
    ) -> None:
        self.correct_score = correct_score
        self.wrong_score = wrong_score
        self.format_bonus = format_bonus
        self.format_penalty = format_penalty
        self.no_answer_score = no_answer_score

    def score(self, solution_str: str, ground_truth: str) -> RewardResult:
        fmt = check_format(solution_str)

        if fmt.answer_text is None:
            return RewardResult(
                score=self.no_answer_score,
                correct=False,
                format_ok=fmt.strict_ok,
                extracted_answer=None,
            )

        correct = is_equivalent(fmt.answer_text, ground_truth)
        base = self.correct_score if correct else self.wrong_score
        base += self.format_bonus if fmt.strict_ok else self.format_penalty

        return RewardResult(
            score=base,
            correct=correct,
            format_ok=fmt.strict_ok,
            extracted_answer=fmt.answer_text,
        )

    def batch_score(self, solution_strs: list[str], ground_truths: list[str]) -> list[RewardResult]:
        """批量打分，供 rollout.py 对一个 group 的多份采样结果一次性打分。"""
        assert len(solution_strs) == len(ground_truths), "solution_strs 与 ground_truths 数量必须一致"
        return [self.score(s, g) for s, g in zip(solution_strs, ground_truths)]


# 默认单例，供快速调用
default_reward = RuleReward()


def compute_score(solution_str: str, ground_truth: str) -> float:
    """轻量打分入口：只返回标量 reward，供 grpo.py 训练循环直接调用。"""
    return default_reward.score(solution_str=solution_str, ground_truth=ground_truth).score
