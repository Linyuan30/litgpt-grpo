# Copyright (c) 2026
"""针对 litgpt_grpo/reward.py 的单元测试。

移植自主线项目 train/reward/test_rule_reward.py，逻辑一致，仅将 unittest
风格改写为 pytest 风格，并适配本项目 compute_score(solution_str, ground_truth)
的轻量签名（去掉了 veRL 专属的 data_source/extra_info 等参数）。
"""

from __future__ import annotations

import pytest

from litgpt_grpo.reward import (
    RuleReward,
    check_format,
    compute_score,
    is_equivalent,
    normalize_answer,
)


class TestFormatCheck:
    def test_strict_format_ok(self):
        text = "<think>因为 1+1=2</think><answer>2</answer>"
        result = check_format(text)
        assert result.strict_ok
        assert result.has_think
        assert result.has_answer
        assert result.answer_text == "2"

    def test_strict_format_with_surrounding_whitespace(self):
        text = "  \n<think>推理过程</think>\n<answer>42</answer>\n  "
        result = check_format(text)
        assert result.strict_ok
        assert result.answer_text == "42"

    def test_missing_think_tag(self):
        text = "答案是 <answer>2</answer>"
        result = check_format(text)
        assert not result.strict_ok
        assert not result.has_think
        assert result.has_answer
        assert result.answer_text == "2"

    def test_missing_answer_tag(self):
        text = "<think>推理过程</think>最终答案是2"
        result = check_format(text)
        assert not result.strict_ok
        assert result.has_think
        assert not result.has_answer
        assert result.answer_text is None

    def test_extra_text_breaks_strict_but_loose_extracts_last_answer(self):
        text = "<think>step1</think><answer>1</answer> 额外多余文本 <answer>2</answer>"
        result = check_format(text)
        assert not result.strict_ok
        assert result.answer_text == "2"

    def test_no_tags_at_all(self):
        text = "这里没有任何标签，直接说答案是2"
        result = check_format(text)
        assert not result.strict_ok
        assert not result.has_think
        assert not result.has_answer
        assert result.answer_text is None


class TestNormalizeAnswer:
    def test_boxed_extraction(self):
        assert normalize_answer("\\boxed{42}") == "42"

    def test_plain_number(self):
        assert normalize_answer("42") == "42"

    def test_comma_thousand_separator(self):
        assert normalize_answer("1,234") == "1234"

    def test_fraction_shorthand(self):
        assert normalize_answer("\\frac12") == "\\frac{1}{2}"

    def test_half_equivalence_string(self):
        assert normalize_answer("0.5") == "\\frac{1}{2}"

    def test_slash_fraction(self):
        assert normalize_answer("3/4") == "\\frac{3}{4}"

    def test_degree_symbol_removed(self):
        assert normalize_answer("90^\\circ") == "90"

    def test_percent_removed(self):
        assert normalize_answer("50\\%") == "50"


class TestIsEquivalent:
    def test_exact_match(self):
        assert is_equivalent("42", "42")

    def test_boxed_vs_plain(self):
        assert is_equivalent("\\boxed{42}", "42")

    def test_fraction_forms_equivalent(self):
        assert is_equivalent("1/2", "\\frac{1}{2}")
        assert is_equivalent("0.5", "\\frac{1}{2}")

    def test_thousand_separator_equivalent(self):
        assert is_equivalent("1,234", "1234")

    def test_wrong_answer(self):
        assert not is_equivalent("41", "42")

    def test_none_inputs(self):
        assert not is_equivalent(None, "42")
        assert not is_equivalent("42", None)

    def test_numeric_tolerance(self):
        assert is_equivalent("3.14159", "3.14159")


class TestRuleRewardScoring:
    @pytest.fixture
    def reward(self):
        return RuleReward(
            correct_score=1.0,
            wrong_score=0.0,
            format_bonus=0.1,
            format_penalty=-0.1,
            no_answer_score=-1.0,
        )

    def test_correct_and_well_formatted(self, reward):
        text = "<think>1+1=2</think><answer>2</answer>"
        result = reward.score(text, "2")
        assert result.correct
        assert result.format_ok
        assert result.score == pytest.approx(1.1)

    def test_correct_but_bad_format(self, reward):
        text = "答案是 <answer>2</answer>，没有think标签"
        result = reward.score(text, "2")
        assert result.correct
        assert not result.format_ok
        assert result.score == pytest.approx(0.9)  # 1.0 - 0.1

    def test_wrong_but_well_formatted(self, reward):
        text = "<think>算错了</think><answer>3</answer>"
        result = reward.score(text, "2")
        assert not result.correct
        assert result.format_ok
        assert result.score == pytest.approx(0.1)  # 0.0 + 0.1

    def test_wrong_and_bad_format(self, reward):
        text = "随便写点什么 <answer>3</answer>"
        result = reward.score(text, "2")
        assert not result.correct
        assert not result.format_ok
        assert result.score == pytest.approx(-0.1)  # 0.0 - 0.1

    def test_no_answer_extracted_gets_min_score(self, reward):
        text = "这段输出完全没有按格式来"
        result = reward.score(text, "2")
        assert not result.correct
        assert result.extracted_answer is None
        assert result.score == -1.0

    def test_reward_hacking_style_copy_number_from_question_still_checked_against_gt(self, reward):
        # 典型 reward hacking 现象之一：模型复制题目中的数字凑答案，
        # 只要凑的数字和 ground_truth 不等价，规则 reward 应判定为错误。
        text = "<think>直接抄题目里的数字</think><answer>100</answer>"
        result = reward.score(text, "42")
        assert not result.correct

    def test_batch_score(self, reward):
        results = reward.batch_score(
            solution_strs=["<think>a</think><answer>2</answer>", "<think>b</think><answer>3</answer>"],
            ground_truths=["2", "2"],
        )
        assert len(results) == 2
        assert results[0].correct
        assert not results[1].correct


class TestComputeScoreInterface:
    """验证本项目轻量版 compute_score(solution_str, ground_truth) 接口可正常调用。"""

    def test_basic_call(self):
        score = compute_score(
            solution_str="<think>1+1=2</think><answer>2</answer>",
            ground_truth="2",
        )
        assert isinstance(score, float)
        assert score > 0

    def test_wrong_answer_gets_low_score(self):
        score = compute_score(
            solution_str="<think>...</think><answer>\\boxed{3}</answer>",
            ground_truth="2",
        )
        assert isinstance(score, float)
        assert score < 1.0
