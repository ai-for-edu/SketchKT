from __future__ import annotations

import re
import os
import json
import math
import warnings
from collections import deque
from fractions import Fraction
from typing import Any, List

from swift.rewards import ORM, orms

try:
    import trl.import_utils as trl_import_utils

    for name in dir(trl_import_utils):
        if name.startswith("_") and name.endswith("_available"):
            value = getattr(trl_import_utils, name)
            if isinstance(value, tuple):
                setattr(trl_import_utils, name, value[0])
except Exception:
    pass


def _patch_swift_grpo_learnability_defaults() -> None:
    try:
        from swift.rlhf_trainers.grpo_trainer import GRPOTrainer
        from swift.rlhf_trainers.rollout_mixin import RolloutTrainerMixin
        from swift.infer_engine.protocol import InferRequest, RolloutInferRequest
    except Exception:
        return

    original_prepare_algorithm_params = GRPOTrainer._prepare_algorithm_params
    original_engine_infer = RolloutTrainerMixin._engine_infer

    if getattr(original_prepare_algorithm_params, "_pvkt_compat_patched", False):
        algorithm_params_patched = True
    else:
        algorithm_params_patched = False

    if not algorithm_params_patched:
        def _prepare_algorithm_params_with_disabled_learnability(self):
            original_prepare_algorithm_params(self)

            self.enable_dynamo = False
            self.enable_learnability = False
            self.enable_dynamo_rollout_allocation = False
            self.enable_learnability_rollout_allocation = False
            self.enable_dynamo_entropy_advantage = False
            self.enable_learnability_entropy_advantage = False
            self.enable_learnability_advantage_weighting = False

            self.dynamo_rollout_n_low = getattr(self.args, "dynamo_n_low", 4)
            self.dynamo_rollout_n_high = getattr(self.args, "dynamo_n_high", 24)
            self.dynamo_initial_budget = getattr(self.args, "dynamo_initial_budget", 8)
            self.dynamo_mastery_threshold = getattr(self.args, "dynamo_mastery_threshold", 0.85)
            self.dynamo_min_priority = getattr(self.args, "dynamo_min_priority", 0.01)
            self.dynamo_entropy_advantage_mode = getattr(self.args, "dynamo_entropy_advantage_mode", "decay5_linearnorm")
            self.dynamo_lambda_min = getattr(self.args, "dynamo_lambda_min", 0.2)
            self.dynamo_mu_max = getattr(self.args, "dynamo_mu_max", 1.2)
            self.dynamo_alpha = getattr(self.args, "dynamo_alpha", 0.5)
            self.dynamo_gamma = getattr(self.args, "dynamo_gamma", 10.0)
            self.dynamo_tau = getattr(self.args, "dynamo_tau", 0.5)

            self.learnability_rollout_n_low = getattr(self.args, "learnability_n_low", 4)
            self.learnability_rollout_n_high = getattr(self.args, "learnability_n_high", 12)
            self.learnability_mastery_threshold = getattr(self.args, "learnability_mastery_threshold", 0.85)
            self.learnability_probe_max_tokens = getattr(self.args, "learnability_probe_max_tokens", 128)
            self.learnability_prefix_fallback_tokens = getattr(self.args, "learnability_prefix_fallback_tokens", 96)
            self.learnability_probe_temperature = getattr(self.args, "learnability_probe_temperature", 0.7)
            self.learnability_probe_top_p = getattr(self.args, "learnability_probe_top_p", 1.0)
            self.learnability_probe_do_sample = getattr(self.args, "learnability_probe_do_sample", False)
            self.learnability_relative_temperature = getattr(self.args, "learnability_relative_temperature", 1.0)
            self.learnability_quality_penalty = getattr(self.args, "learnability_quality_penalty", 0.5)
            self.learnability_score_power = getattr(self.args, "learnability_score_power", 1.5)
            self.learnability_rollout_decay = getattr(self.args, "learnability_rollout_decay", 1.0)
            self.learnability_allocation_mode = getattr(self.args, "learnability_allocation_mode", "soft")
            self.learnability_prefilter_ratio = getattr(self.args, "learnability_prefilter_ratio", 1.0)
            self.learnability_prefilter_topk = getattr(self.args, "learnability_prefilter_topk", 0)
            self.learnability_prefilter_metric = getattr(self.args, "learnability_prefilter_metric", "allocation_weight")
            self.learnability_weight_min = getattr(self.args, "learnability_weight_min", 0.6)
            self.learnability_weight_max = getattr(self.args, "learnability_weight_max", 1.2)
            self.learnability_use_ema_score = getattr(self.args, "learnability_use_ema_score", False)
            self.learnability_ema_decay = getattr(self.args, "learnability_ema_decay", 0.9)
            self.learnability_oversample_ratio = getattr(self.args, "learnability_oversample_ratio", 1)
            self.learnability_use_pool = getattr(self.args, "learnability_use_pool", False)
            self.learnability_pool_accuracy_threshold = getattr(self.args, "learnability_pool_accuracy_threshold", 0.5)
            self.learnability_use_sorted_pool = getattr(self.args, "learnability_use_sorted_pool", False)

            self._dynamo_prompt_stats = {}
            self._learnability_prompt_stats = {}
            self._learnability_pool_buffer = deque()
            self._learnability_pool_examples = []
            self._learnability_pool_cursor = 0
            self._learnability_sorted_queue = deque()
            self._learnability_sorted_queue_initialized = False
            self._learnability_sorted_pool_graduated = 0
            self._learnability_sorted_working_set = deque()
            self.dynamic_rollout_metric_prefix = None
            self.dynamic_entropy_metric_prefix = None

        _prepare_algorithm_params_with_disabled_learnability._pvkt_compat_patched = True
        GRPOTrainer._prepare_algorithm_params = _prepare_algorithm_params_with_disabled_learnability

    if getattr(original_engine_infer, "_pvkt_compat_patched", False):
        return

    def _engine_infer_with_clean_requests(self, infer_requests, *args, **kwargs):
        if infer_requests and not isinstance(infer_requests[0], RolloutInferRequest):
            infer_requests = self.inputs2requests(infer_requests)
        if infer_requests and self.vllm_mode != "server":
            infer_requests = [
                InferRequest(
                    messages=request.messages,
                    images=request.images,
                    audios=request.audios,
                    videos=request.videos,
                    tools=request.tools,
                    objects=request.objects,
                )
                for request in infer_requests
            ]
        return original_engine_infer(self, infer_requests, *args, **kwargs)

    _engine_infer_with_clean_requests._pvkt_compat_patched = True
    RolloutTrainerMixin._engine_infer = _engine_infer_with_clean_requests


def _patch_swift_grpo_eval_temperature() -> None:
    eval_temperature = os.environ.get("PVKT_EVAL_TEMPERATURE")
    if eval_temperature in (None, ""):
        return
    try:
        eval_temperature_value = float(eval_temperature)
    except ValueError:
        return
    try:
        from swift.rlhf_trainers.grpo_trainer import GRPOTrainer
    except Exception:
        return

    original_generate_completions = GRPOTrainer._generate_completions
    if getattr(original_generate_completions, "_pvkt_eval_temperature_patched", False):
        return

    def _generate_completions_with_eval_temperature(self, inputs):
        if self.model.training:
            return original_generate_completions(self, inputs)

        old_temperature = getattr(self, "temperature", None)
        old_request_temperature = getattr(getattr(self, "request_config", None), "temperature", None)
        try:
            self.temperature = eval_temperature_value
            if getattr(self, "request_config", None) is not None:
                self.request_config.temperature = eval_temperature_value
            return original_generate_completions(self, inputs)
        finally:
            if old_temperature is not None:
                self.temperature = old_temperature
            if getattr(self, "request_config", None) is not None:
                self.request_config.temperature = old_request_temperature

    _generate_completions_with_eval_temperature._pvkt_eval_temperature_patched = True
    GRPOTrainer._generate_completions = _generate_completions_with_eval_temperature


ANSWER_RE = re.compile(r"<answer>\s*(correct|incorrect)\s*</answer>", re.S)
STUDENT_ANSWER_RE = re.compile(r"<student_answer>\s*([\s\S]*?)\s*</student_answer>", re.S)
STUDENT_ANSWER_VARIANTS_RE = re.compile(r"<student_answer_variants>\s*([\s\S]*?)\s*</student_answer_variants>", re.S)
THINK_RE = re.compile(r"<think>\s*([\s\S]*?)\s*</think>", re.S)
STRICT_FORMAT_RE = re.compile(
    r"^(?:<think>\s*)?[\s\S]+?</think>\s*<student_answer>[\s\S]*?</student_answer>\s*"
    r"<answer>\s*(correct|incorrect)\s*</answer>\s*(?:<\|im_end\|>)?\s*$"
)
PROCESS_OBSERVATION_TERMS = (
    "草稿",
    "图中",
    "可见",
    "观察",
    "写有",
    "列出",
    "计算",
    "步骤",
    "方程",
    "等式",
    "化简",
    "代入",
    "推导",
)
PROCESS_WEAK_TERMS = (
    "证据不足",
    "无法确定",
    "无法直接",
    "没有看到",
    "未见",
    "未出现",
    "看不清",
    "无法识别",
    "几乎空白",
    "常见解法",
    "推测",
    "可能",
)
PROCESS_KC_TERMS = (
    "知识点",
    "概念",
    "公式",
    "列式",
    "计算",
    "步骤",
    "方法",
    "错误",
    "掌握",
)


def _extract_answer(text: str | None) -> str | None:
    match = ANSWER_RE.search(text or "")
    if not match:
        return None
    return match.group(1)


def _extract_student_answer(text: str | None) -> str | None:
    match = STUDENT_ANSWER_RE.search(text or "")
    if not match:
        return None
    return _normalize_student_answer(match.group(1))


def _extract_student_answer_raw(text: str | None) -> str | None:
    match = STUDENT_ANSWER_RE.search(text or "")
    if not match:
        return None
    value = match.group(1).strip()
    return value or None


def _extract_think(text: str | None) -> str:
    match = THINK_RE.search(text or "")
    if not match:
        return ""
    return match.group(1).strip()


def _normalize_student_answer(text: str | None) -> str:
    value = str(text or "").strip().lower()
    value = re.sub(r"\s+", "", value)
    value = value.replace("，", ",").replace("；", ";").replace("：", ":")
    value = value.replace("（", "(").replace("）", ")")
    value = value.replace("。", "").replace("．", "")
    return value


def _normalize_equiv_text(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    text = re.sub(r"\\(?:mathrm|text|operatorname|rm)\s*\{([^{}]*)\}", r"\1", text)
    text = text.replace("\\,", "").replace("\\!", "")
    text = text.replace("；", ";").replace("，", ",")
    text = text.replace("（", "(").replace("）", ")")
    text = text.replace("﹣", "-").replace("－", "-")
    text = text.replace("×", "*").replace("\\times", "*").replace("\\cdot", "*")
    text = text.replace("÷", "/")
    text = _normalize_sqrt_text(text)
    text = re.sub(r"\s+", "", text)
    return text.strip("$")


def _normalize_sqrt_text(text: str) -> str:
    text = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"\\sqrt{\1}", text)
    text = re.sub(r"\\sqrt\s+([0-9a-zA-Z.]+)", r"\\sqrt{\1}", text)
    text = re.sub(r"[√]\s*\{([^{}]+)\}", r"\\sqrt{\1}", text)
    text = re.sub(r"[√]\s*([0-9a-zA-Z.]+)", r"\\sqrt{\1}", text)
    text = re.sub(r"根号\s*\{([^{}]+)\}", r"\\sqrt{\1}", text)
    text = re.sub(r"根号\s*([0-9a-zA-Z.]+)", r"\\sqrt{\1}", text)
    return text


def _strip_wrappers(text: str) -> str:
    text = _normalize_equiv_text(text)
    text = re.sub(r"^\\\((.*)\\\)$", r"\1", text)
    text = re.sub(r"^\\\[(.*)\\\]$", r"\1", text)
    return text.strip("$")


def _split_top_level_semicolon(text: Any) -> list[str]:
    raw = str(text or "").strip().strip("$")
    raw = raw.replace("；", ";")
    raw = re.sub(r"^\\\((.*)\\\)$", r"\1", raw, flags=re.S)
    raw = re.sub(r"^\\\[(.*)\\\]$", r"\1", raw, flags=re.S)
    if not raw:
        return []
    return [part for part in re.split(r"[;；]", raw) if part != ""]


def _split_top_level_alternatives(text: Any) -> list[str]:
    raw = str(text or "").strip()
    if not raw:
        return []
    # In the PVKT data, gold alternatives are written as "expr / expr".
    # A bare "1/2" remains a fraction/division, not an alternative list.
    parts = [p.strip() for p in re.split(r"\s+[/／]\s+", raw) if p.strip()]
    return parts or [raw]


def _strip_assignment(text: str) -> str:
    text = _strip_wrappers(text)
    if "=" in text:
        left, right = text.split("=", 1)
        if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", left):
            return right
    return text


def _group_after(text: str, idx: int) -> tuple[str, int] | None:
    if idx >= len(text):
        return None
    if text[idx] == "{":
        depth = 0
        start = idx + 1
        for pos in range(idx, len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:pos], pos + 1
        return None
    match = re.match(r"[A-Za-z0-9.\\]+", text[idx:])
    if not match:
        return None
    return match.group(0), idx + len(match.group(0))


def _replace_latex_frac(text: str) -> str:
    text = _strip_assignment(text)
    while "\\frac" in text:
        idx = text.find("\\frac")
        whole = re.match(r"(\d+)\\frac", text[idx - 1 :] if idx > 0 else "")
        mixed_prefix = ""
        mixed_start = idx
        if whole and idx > 0:
            # Handled by the regex pass below; keep the parser simple here.
            pass
        first = _group_after(text, idx + len("\\frac"))
        if first is None:
            break
        second = _group_after(text, first[1])
        if second is None:
            break
        num, den = first[0], second[0]
        text = text[:idx] + f"(({_replace_latex_frac(num)})/({_replace_latex_frac(den)}))" + text[second[1] :]
    return text


def _replace_mixed_numbers(text: str) -> str:
    pattern = re.compile(r"(?<![A-Za-z0-9])([+-]?\d+)\\frac")
    while True:
        match = pattern.search(text)
        if not match:
            return text
        idx = match.end() - len("\\frac")
        first = _group_after(text, idx + len("\\frac"))
        if first is None:
            return text
        second = _group_after(text, first[1])
        if second is None:
            return text
        whole = match.group(1)
        sign = "-" if whole.startswith("-") else ""
        whole_abs = whole[1:] if whole.startswith(("+", "-")) else whole
        replacement = f"({sign}{whole_abs}+(({_replace_latex_frac(first[0])})/({_replace_latex_frac(second[0])})))"
        text = text[: match.start()] + replacement + text[second[1] :]


def _replace_latex_sqrt(text: str) -> str:
    text = _normalize_sqrt_text(text)
    while "\\sqrt" in text:
        idx = text.find("\\sqrt")
        group = _group_after(text, idx + len("\\sqrt"))
        if group is None:
            break
        text = text[:idx] + f"sqrt({_replace_latex_sqrt(group[0])})" + text[group[1] :]
    return text


def _prepare_numeric_expr(text: str) -> str:
    text = _replace_mixed_numbers(text)
    text = _replace_latex_frac(text)
    text = _replace_latex_sqrt(text)
    text = re.sub(r"(厘米|立方厘米|平方米|平方分米|立方米|元|人|只|个|度|cm|m|dm|kg|%)$", "", text)
    text = text.replace("{", "").replace("}", "")
    text = text.replace("\\pi", str(math.pi)).replace("π", str(math.pi))
    text = re.sub(r"\^([+-]?\d+)", r"**\1", text)
    text = re.sub(r"(?<=[0-9)])(?=sqrt\()", "*", text)
    text = re.sub(r"(?<=[0-9)])(?=\()", "*", text)
    text = re.sub(r"(?<=\))(?=[0-9])", "*", text)
    return text


def _parse_number(text: str) -> float | Fraction | None:
    text = _prepare_numeric_expr(text)
    if not text:
        return None
    if not re.fullmatch(r"[0-9+\-*/().sqrt]+", text):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            value = eval(text, {"__builtins__": {}}, {"sqrt": math.sqrt})
    except Exception:
        return None
    if not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    if "sqrt" in text or "." in text:
        return float(value)
    try:
        return Fraction(str(value)).limit_denominator(10_000_000)
    except Exception:
        return float(value)


def _parse_monomial(text: str) -> tuple[Fraction, tuple[tuple[str, int], ...]] | None:
    text = _replace_latex_frac(_strip_assignment(text))
    text = text.replace("{", "").replace("}", "").replace(" ", "")
    if not text:
        return None
    if re.search(r"(?<!^)[+\-]", text):
        return None
    coeff = Fraction(1)
    vars_: dict[str, int] = {}
    sign = -1 if text.startswith("-") else 1
    text = text[1:] if text.startswith(("+", "-")) else text

    def consume_factor(factor: str, power_sign: int) -> bool:
        nonlocal coeff
        factor = factor.strip("()")
        if not factor:
            return True
        number = _parse_number(factor)
        if number is not None:
            if float(number) == 0.0 and power_sign < 0:
                return False
            frac = Fraction(str(float(number))).limit_denominator(10_000_000)
            coeff *= frac if power_sign > 0 else Fraction(1, 1) / frac
            return True
        pos = 0
        saw_var = False
        while pos < len(factor):
            ch = factor[pos]
            if ch == "*":
                pos += 1
                continue
            if ch.isdigit() or ch == ".":
                match = re.match(r"\d+(?:\.\d+)?", factor[pos:])
                if not match:
                    return False
                numeric = Fraction(match.group(0))
                if numeric == 0 and power_sign < 0:
                    return False
                coeff *= numeric if power_sign > 0 else Fraction(1, 1) / numeric
                pos += len(match.group(0))
                continue
            if ch.isalpha():
                var = ch
                pos += 1
                exp = 1
                if pos < len(factor) and factor[pos] == "^":
                    pos += 1
                    match = re.match(r"-?\d+", factor[pos:])
                    if not match:
                        return False
                    exp = int(match.group(0))
                    pos += len(match.group(0))
                vars_[var] = vars_.get(var, 0) + power_sign * exp
                saw_var = True
                continue
            return False
        return saw_var

    depth = 0
    cur: list[str] = []
    factors: list[tuple[str, int]] = []
    op = 1
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if depth == 0 and ch in "*/":
            factors.append(("".join(cur), op))
            cur = []
            op = 1 if ch == "*" else -1
        else:
            cur.append(ch)
    factors.append(("".join(cur), op))
    for factor, power_sign in factors:
        if not consume_factor(factor, power_sign):
            return None
    coeff *= sign
    vars_ = {key: value for key, value in vars_.items() if value != 0}
    return coeff, tuple(sorted(vars_.items()))


def _single_answer_equivalent(a: Any, b: Any) -> bool:
    nx = _normalize_equiv_text(_strip_assignment(str(a or "")))
    ny = _normalize_equiv_text(_strip_assignment(str(b or "")))
    if not nx or not ny:
        return False
    if nx == ny:
        return True
    if nx.replace("{", "").replace("}", "") == ny.replace("{", "").replace("}", ""):
        return True
    vx = _parse_number(nx)
    vy = _parse_number(ny)
    if vx is not None and vy is not None:
        return abs(float(vx) - float(vy)) <= 1e-8
    mx = _parse_monomial(nx)
    my = _parse_monomial(ny)
    if mx is not None and my is not None:
        return mx == my
    return False


def _answer_equivalent(a: Any, b: Any) -> bool:
    parts_a = _split_top_level_semicolon(a)
    parts_b = _split_top_level_semicolon(b)
    if not parts_a or not parts_b or len(parts_a) != len(parts_b):
        return False
    for part_a, part_b in zip(parts_a, parts_b):
        alts_a = _split_top_level_alternatives(part_a)
        alts_b = _split_top_level_alternatives(part_b)
        if not any(_single_answer_equivalent(x, y) for x in alts_a for y in alts_b):
            return False
    return True


def _extract_student_answer_variants(text: str | None) -> list[str]:
    match = STUDENT_ANSWER_VARIANTS_RE.search(text or "")
    if not match:
        return []
    raw = match.group(1).strip()
    return _expand_candidate_values(raw)


def _expand_candidate_values(raw: str) -> list[str]:
    values: list[Any] = []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            values = parsed
        elif isinstance(parsed, dict):
            values = [
                parsed.get("canonical_student_answer"),
                *(parsed.get("equivalent_forms") or []),
                *(parsed.get("same_behavior_variants") or []),
            ]
    except Exception:
        values = [part.strip() for part in re.split(r"[\n|]", raw) if part.strip()]
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text_value = str(value or "").strip()
        key = _normalize_student_answer(text_value)
        if text_value and key not in seen:
            seen.add(key)
            out.append(text_value)
    return out


def _student_answer_candidates(solution_text: str | None) -> list[str]:
    values = []
    actual_raw = _extract_student_answer_raw(solution_text)
    if actual_raw:
        expanded = _expand_candidate_values(actual_raw)
        values.extend(expanded or [actual_raw])
    values.extend(_extract_student_answer_variants(solution_text))
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = _normalize_student_answer(value)
        if key and key not in seen:
            seen.add(key)
            out.append(value)
    return out


class PVKTVerification(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            pred_answer = _extract_answer(completion)
            gold_answer = _extract_answer(gold)
            rewards.append(1.0 if pred_answer is not None and pred_answer == gold_answer else 0.0)
        return rewards


class PVKTFinalAnswer(PVKTVerification):
    pass


class PVKTFinalSigned(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        correct_reward = float(os.environ.get("PVKT_FINAL_SIGNED_CORRECT_REWARD", "1.0"))
        wrong_penalty = float(os.environ.get("PVKT_FINAL_SIGNED_WRONG_PENALTY", "-1.0"))
        missing_parse_reward = float(os.environ.get("PVKT_FINAL_SIGNED_MISSING_PARSE_REWARD", "-1.0"))
        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            pred_label = _extract_answer(completion)
            gold_label = _extract_answer(gold)
            if pred_label is None or gold_label is None:
                rewards.append(missing_parse_reward)
            else:
                rewards.append(correct_reward if pred_label == gold_label else wrong_penalty)
        return rewards


class PVKTStudentAnswer(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            pred_answer = _extract_student_answer(completion)
            gold_answer = _extract_student_answer(gold)
            rewards.append(1.0 if pred_answer and gold_answer and pred_answer == gold_answer else 0.0)
        return rewards


class PVKTStudentAnswerEquiv(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            pred_answer = _extract_student_answer(completion)
            candidates = _student_answer_candidates(gold)
            rewards.append(
                1.0
                if pred_answer and candidates and any(_answer_equivalent(pred_answer, candidate) for candidate in candidates)
                else 0.0
            )
        return rewards


class PVKTFormat(ORM):
    def __call__(self, completions, **kwargs) -> List[float]:
        return [1.0 if STRICT_FORMAT_RE.match(completion or "") else 0.0 for completion in completions]


class PVKTLengthPenalty(ORM):
    def __call__(self, completions, **kwargs) -> List[float]:
        unit = os.environ.get("PVKT_LENGTH_UNIT", "chars").strip().lower()
        max_chars = int(os.environ.get("PVKT_LENGTH_MAX_CHARS", "1024"))
        max_words = int(os.environ.get("PVKT_LENGTH_MAX_WORDS", str(max_chars)))
        penalty = float(os.environ.get("PVKT_LENGTH_PENALTY", "-1.0"))
        rewards: list[float] = []
        for completion in completions:
            text = completion or ""
            length = len(re.findall(r"\S+", text)) if unit == "words" else len(text)
            threshold = max_words if unit == "words" else max_chars
            rewards.append(0.0 if length <= threshold else penalty)
        return rewards


class PVKTProcessGrounding(ORM):
    def __call__(self, completions, **kwargs) -> List[float]:
        min_chars = int(os.environ.get("PVKT_PROCESS_MIN_CHARS", "80"))
        observation_weight = float(os.environ.get("PVKT_PROCESS_OBSERVATION_WEIGHT", "0.45"))
        kc_weight = float(os.environ.get("PVKT_PROCESS_KC_WEIGHT", "0.25"))
        answer_mention_weight = float(os.environ.get("PVKT_PROCESS_ANSWER_MENTION_WEIGHT", "0.2"))
        weak_penalty = float(os.environ.get("PVKT_PROCESS_WEAK_PENALTY", "0.35"))
        rewards: list[float] = []
        for completion in completions:
            think = _extract_think(completion)
            pred_student = _extract_student_answer(completion)
            if not think:
                rewards.append(0.0)
                continue

            score = 0.1
            if len(think) >= min_chars:
                score += 0.2
            if any(term in think for term in PROCESS_OBSERVATION_TERMS):
                score += observation_weight
            if any(term in think for term in PROCESS_KC_TERMS):
                score += kc_weight
            if pred_student and pred_student in _normalize_student_answer(think):
                score += answer_mention_weight
            if any(term in think for term in PROCESS_WEAK_TERMS):
                score -= weak_penalty
            rewards.append(max(0.0, min(1.0, score)))
        return rewards


class PVKTKCAwareReasoning(ORM):
    def __call__(self, completions, **kwargs) -> List[float]:
        rewards: list[float] = []
        for completion in completions:
            think = _extract_think(completion)
            if not think:
                rewards.append(0.0)
                continue
            kc_hits = sum(1 for term in PROCESS_KC_TERMS if term in think)
            error_or_mastery = any(term in think for term in ("错误", "掌握", "不熟", "缺少", "正确", "薄弱"))
            rewards.append(min(1.0, 0.2 * kc_hits + (0.3 if error_or_mastery else 0.0)))
        return rewards


GOLD_ANSWER_RE = re.compile(r"<gold_answer>\s*([\s\S]*?)\s*</gold_answer>", re.S)


def _extract_gold_answer(text: str | None) -> str | None:
    match = GOLD_ANSWER_RE.search(text or "")
    if not match:
        return None
    return _normalize_student_answer(match.group(1))


def _extract_gold_answer_raw(text: str | None) -> str | None:
    match = GOLD_ANSWER_RE.search(text or "")
    if not match:
        return None
    value = match.group(1).strip()
    return value or None


class PVKTConsistency(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            pred_label = _extract_answer(completion)
            pred_student = _extract_student_answer(completion)
            reference_answer = _extract_gold_answer(gold)
            actual_student = _extract_student_answer(gold)
            gold_label = _extract_answer(gold)
            if pred_label is None or pred_student is None:
                rewards.append(0.0)
                continue
            if reference_answer:
                expected_label = "correct" if pred_student == reference_answer else "incorrect"
                rewards.append(1.0 if pred_label == expected_label else 0.0)
                continue
            if actual_student and gold_label and pred_student == actual_student:
                rewards.append(1.0 if pred_label == gold_label else 0.0)
                continue
            rewards.append(0.0)
        return rewards


class PVKTConsistencyEquiv(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            pred_label = _extract_answer(completion)
            pred_student = _extract_student_answer(completion)
            reference_answer = _extract_gold_answer_raw(gold)
            actual_candidates = _student_answer_candidates(gold)
            gold_label = _extract_answer(gold)
            if pred_label is None or pred_student is None:
                rewards.append(0.0)
                continue
            if reference_answer:
                expected_label = "correct" if _answer_equivalent(pred_student, reference_answer) else "incorrect"
                rewards.append(1.0 if pred_label == expected_label else 0.0)
                continue
            if actual_candidates and gold_label and any(
                _answer_equivalent(pred_student, candidate) for candidate in actual_candidates
            ):
                rewards.append(1.0 if pred_label == gold_label else 0.0)
                continue
            rewards.append(0.0)
        return rewards


def _any_answer_equivalent(answer: Any, candidates: list[str]) -> bool:
    return bool(answer and candidates and any(_answer_equivalent(answer, candidate) for candidate in candidates))


def _reference_answer_candidates(solution_text: str | None) -> list[str]:
    reference = _extract_gold_answer_raw(solution_text)
    return [reference] if reference else []


def _reference_or_correct_candidate_equivalent(pred_student: str | None, solution_text: str | None) -> bool:
    if _any_answer_equivalent(pred_student, _reference_answer_candidates(solution_text)):
        return True
    if _extract_answer(solution_text) != "correct":
        return False
    return _any_answer_equivalent(pred_student, _student_answer_candidates(solution_text))


class PVKTLogicEquivClean(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        consistent_reward = float(os.environ.get("PVKT_LOGIC_EQUIV_CLEAN_CONSISTENT_REWARD", "1.0"))
        inconsistent_penalty = float(os.environ.get("PVKT_LOGIC_EQUIV_CLEAN_INCONSISTENT_PENALTY", "-1.0"))
        missing_parse_reward = float(os.environ.get("PVKT_LOGIC_EQUIV_CLEAN_MISSING_PARSE_REWARD", "-1.0"))
        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            pred_label = _extract_answer(completion)
            pred_student = _extract_student_answer(completion)
            if pred_label is None or pred_student is None:
                rewards.append(missing_parse_reward)
                continue

            ref_like = _reference_or_correct_candidate_equivalent(pred_student, gold)
            consistent = (pred_label == "correct" and ref_like) or (pred_label == "incorrect" and not ref_like)
            rewards.append(consistent_reward if consistent else inconsistent_penalty)
        return rewards


class PVKTWrongStudentHit(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        hit_reward = float(os.environ.get("PVKT_WRONG_STUDENT_HIT_REWARD", "1.0"))
        miss_reward = float(os.environ.get("PVKT_WRONG_STUDENT_HIT_MISS_REWARD", "0.0"))
        missing_parse_reward = float(os.environ.get("PVKT_WRONG_STUDENT_HIT_MISSING_PARSE_REWARD", "0.0"))
        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            pred_label = _extract_answer(completion)
            gold_label = _extract_answer(gold)
            pred_student = _extract_student_answer(completion)
            if pred_label is None or gold_label is None or pred_student is None:
                rewards.append(missing_parse_reward)
                continue
            if gold_label != "incorrect" or pred_label != "incorrect":
                rewards.append(miss_reward)
                continue
            rewards.append(
                hit_reward
                if _any_answer_equivalent(pred_student, _student_answer_candidates(gold))
                else miss_reward
            )
        return rewards


class PVKTLogicEquiv(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        consistency_reward = float(os.environ.get("PVKT_LOGIC_EQUIV_CONSISTENT_REWARD", "0.3"))
        inconsistency_penalty = float(os.environ.get("PVKT_LOGIC_EQUIV_INCONSISTENT_PENALTY", "-0.3"))
        student_reward = float(os.environ.get("PVKT_LOGIC_EQUIV_STUDENT_REWARD", "0.3"))
        correct_student_reward = float(os.environ.get("PVKT_LOGIC_EQUIV_CORRECT_STUDENT_REWARD", str(student_reward)))
        incorrect_student_reward = float(os.environ.get("PVKT_LOGIC_EQUIV_INCORRECT_STUDENT_REWARD", str(student_reward)))
        copied_reference_penalty = float(os.environ.get("PVKT_LOGIC_EQUIV_COPIED_REFERENCE_PENALTY", "-0.5"))
        final_wrong_penalty = float(os.environ.get("PVKT_LOGIC_EQUIV_FINAL_WRONG_PENALTY", "-1.0"))
        missing_parse_reward = float(os.environ.get("PVKT_LOGIC_EQUIV_MISSING_PARSE_REWARD", "-0.5"))
        cap_when_final_wrong = os.environ.get("PVKT_LOGIC_EQUIV_CAP_WHEN_FINAL_WRONG", "1").strip().lower()
        cap_auxiliary = cap_when_final_wrong not in {"0", "false", "no"}

        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            pred_label = _extract_answer(completion)
            gold_label = _extract_answer(gold)
            pred_student = _extract_student_answer(completion)
            reference_candidates = _reference_answer_candidates(gold)
            actual_candidates = _student_answer_candidates(gold)

            if pred_label is None or gold_label is None or pred_student is None:
                rewards.append(missing_parse_reward)
                continue

            eq_ref = _any_answer_equivalent(pred_student, reference_candidates)
            final_ok = pred_label == gold_label
            consistent = (pred_label == "correct") == eq_ref
            if gold_label == "correct":
                student_ok = eq_ref
            else:
                student_ok = _any_answer_equivalent(pred_student, actual_candidates)
            copied_reference_when_wrong = gold_label == "incorrect" and eq_ref

            score = consistency_reward if consistent else inconsistency_penalty
            if student_ok:
                if gold_label == "correct":
                    score += correct_student_reward
                else:
                    score += incorrect_student_reward
            if copied_reference_when_wrong:
                score += copied_reference_penalty
            if not final_ok:
                score += final_wrong_penalty
            if cap_auxiliary and not final_ok:
                score = min(score, 0.0)
            rewards.append(score)
        return rewards


class PVKTLogicClean(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        final_reward = float(os.environ.get("PVKT_LOGIC_CLEAN_FINAL_REWARD", "1.0"))
        final_penalty = float(os.environ.get("PVKT_LOGIC_CLEAN_FINAL_PENALTY", "-1.0"))
        consistent_reward = float(os.environ.get("PVKT_LOGIC_CLEAN_CONSISTENT_REWARD", "1.0"))
        inconsistent_penalty = float(os.environ.get("PVKT_LOGIC_CLEAN_INCONSISTENT_PENALTY", "-1.0"))
        wrong_student_bonus = float(os.environ.get("PVKT_LOGIC_CLEAN_WRONG_STUDENT_BONUS", "0.5"))
        correct_student_bonus = float(os.environ.get("PVKT_LOGIC_CLEAN_CORRECT_STUDENT_BONUS", "0.0"))
        copied_reference_penalty = float(os.environ.get("PVKT_LOGIC_CLEAN_COPIED_REFERENCE_PENALTY", "-0.5"))
        missing_parse_reward = float(os.environ.get("PVKT_LOGIC_CLEAN_MISSING_PARSE_REWARD", "-1.0"))

        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            pred_label = _extract_answer(completion)
            gold_label = _extract_answer(gold)
            pred_student = _extract_student_answer(completion)
            reference_candidates = _reference_answer_candidates(gold)
            actual_candidates = _student_answer_candidates(gold)

            if pred_label is None or gold_label is None or pred_student is None:
                rewards.append(missing_parse_reward)
                continue

            eq_ref = _any_answer_equivalent(pred_student, reference_candidates)
            final_ok = pred_label == gold_label
            consistent = (pred_label == "correct") == eq_ref

            score = final_reward if final_ok else final_penalty
            score += consistent_reward if consistent else inconsistent_penalty

            if final_ok and consistent:
                if gold_label == "incorrect" and _any_answer_equivalent(pred_student, actual_candidates):
                    score += wrong_student_bonus
                elif gold_label == "correct" and eq_ref:
                    score += correct_student_bonus

            if gold_label == "incorrect" and eq_ref:
                score += copied_reference_penalty

            rewards.append(score)
        return rewards


def _logic_clean_state(completion: str | None, gold: str | None) -> dict[str, Any]:
    pred_label = _extract_answer(completion)
    gold_label = _extract_answer(gold)
    pred_student = _extract_student_answer(completion)
    reference_candidates = _reference_answer_candidates(gold)
    actual_candidates = _student_answer_candidates(gold)

    parsed = pred_label is not None and gold_label is not None and pred_student is not None
    if not parsed:
        return {"parsed": False}

    eq_ref = _any_answer_equivalent(pred_student, reference_candidates)
    final_ok = pred_label == gold_label
    consistent = (pred_label == "correct") == eq_ref
    wrong_student_hit = (
        final_ok
        and consistent
        and gold_label == "incorrect"
        and _any_answer_equivalent(pred_student, actual_candidates)
    )
    correct_student_hit = final_ok and consistent and gold_label == "correct" and eq_ref
    copied_reference_when_wrong = gold_label == "incorrect" and eq_ref

    return {
        "parsed": True,
        "gold_label": gold_label,
        "eq_ref": eq_ref,
        "final_ok": final_ok,
        "consistent": consistent,
        "wrong_student_hit": wrong_student_hit,
        "correct_student_hit": correct_student_hit,
        "copied_reference_when_wrong": copied_reference_when_wrong,
    }


class PVKTLogicCleanFinal(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        final_reward = float(os.environ.get("PVKT_LOGIC_CLEAN_FINAL_REWARD", "1.0"))
        final_penalty = float(os.environ.get("PVKT_LOGIC_CLEAN_FINAL_PENALTY", "-1.0"))
        missing_parse_reward = float(os.environ.get("PVKT_LOGIC_CLEAN_MISSING_PARSE_REWARD", "-1.0"))
        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            state = _logic_clean_state(completion, gold)
            if not state["parsed"]:
                rewards.append(missing_parse_reward)
            else:
                rewards.append(final_reward if state["final_ok"] else final_penalty)
        return rewards


class PVKTLogicCleanConsistency(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        consistent_reward = float(os.environ.get("PVKT_LOGIC_CLEAN_CONSISTENT_REWARD", "1.0"))
        inconsistent_penalty = float(os.environ.get("PVKT_LOGIC_CLEAN_INCONSISTENT_PENALTY", "-1.0"))
        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            state = _logic_clean_state(completion, gold)
            if not state["parsed"]:
                rewards.append(0.0)
            else:
                rewards.append(consistent_reward if state["consistent"] else inconsistent_penalty)
        return rewards


class PVKTLogicCleanStudentBonus(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        wrong_student_bonus = float(os.environ.get("PVKT_LOGIC_CLEAN_WRONG_STUDENT_BONUS", "0.5"))
        correct_student_bonus = float(os.environ.get("PVKT_LOGIC_CLEAN_CORRECT_STUDENT_BONUS", "0.0"))
        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            state = _logic_clean_state(completion, gold)
            if not state["parsed"]:
                rewards.append(0.0)
            elif state["wrong_student_hit"]:
                rewards.append(wrong_student_bonus)
            elif state["correct_student_hit"]:
                rewards.append(correct_student_bonus)
            else:
                rewards.append(0.0)
        return rewards


class PVKTLogicCleanCopyReferencePenalty(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        copied_reference_penalty = float(os.environ.get("PVKT_LOGIC_CLEAN_COPIED_REFERENCE_PENALTY", "-0.5"))
        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            state = _logic_clean_state(completion, gold)
            if state["parsed"] and state["copied_reference_when_wrong"]:
                rewards.append(copied_reference_penalty)
            else:
                rewards.append(0.0)
        return rewards


class PVKTAntiShortcut(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        missing_parse_reward = float(os.environ.get("PVKT_ANTISHORTCUT_MISSING_PARSE_REWARD", "-0.5"))
        copied_reference_penalty = float(os.environ.get("PVKT_ANTISHORTCUT_COPIED_REFERENCE_PENALTY", "-1.0"))
        exact_student_correct_reward = float(os.environ.get("PVKT_ANTISHORTCUT_EXACT_STUDENT_CORRECT_REWARD", "1.0"))
        exact_student_wrong_reward = float(os.environ.get("PVKT_ANTISHORTCUT_EXACT_STUDENT_WRONG_REWARD", "0.0"))
        final_correct_student_mismatch_penalty = float(
            os.environ.get("PVKT_ANTISHORTCUT_FINAL_CORRECT_STUDENT_MISMATCH_PENALTY", "-0.6")
        )
        final_wrong_student_mismatch_penalty = float(
            os.environ.get("PVKT_ANTISHORTCUT_FINAL_WRONG_STUDENT_MISMATCH_PENALTY", "-0.4")
        )
        rewards: list[float] = []
        for completion, gold in zip(completions, solution):
            pred_label = _extract_answer(completion)
            pred_student = _extract_student_answer(completion)
            gold_label = _extract_answer(gold)
            actual_student = _extract_student_answer(gold)
            reference_answer = _extract_gold_answer(gold)

            if pred_label is None or pred_student is None or gold_label is None:
                rewards.append(missing_parse_reward)
                continue

            copied_reference = bool(
                reference_answer
                and pred_student == reference_answer
                and (not actual_student or actual_student != reference_answer)
            )
            exact_student = bool(actual_student and pred_student == actual_student)

            if copied_reference and gold_label == "incorrect":
                rewards.append(copied_reference_penalty)
            elif exact_student and pred_label == gold_label:
                rewards.append(exact_student_correct_reward)
            elif exact_student:
                rewards.append(exact_student_wrong_reward)
            elif pred_label == gold_label:
                rewards.append(final_correct_student_mismatch_penalty)
            else:
                rewards.append(final_wrong_student_mismatch_penalty)
        return rewards


orms["pvkt_verification"] = PVKTVerification
orms["pvkt_final"] = PVKTFinalAnswer
orms["pvkt_final_signed"] = PVKTFinalSigned
orms["pvkt_answer"] = PVKTStudentAnswer
orms["pvkt_student_answer"] = PVKTStudentAnswer
orms["pvkt_answer_equiv"] = PVKTStudentAnswerEquiv
orms["pvkt_student_answer_equiv"] = PVKTStudentAnswerEquiv
orms["pvkt_format"] = PVKTFormat
orms["pvkt_length"] = PVKTLengthPenalty
orms["pvkt_length_penalty"] = PVKTLengthPenalty
orms["pvkt_process_grounding"] = PVKTProcessGrounding
orms["pvkt_kc_aware"] = PVKTKCAwareReasoning
orms["pvkt_consistency"] = PVKTConsistency
orms["pvkt_consistency_equiv"] = PVKTConsistencyEquiv
orms["pvkt_logic_equiv_clean"] = PVKTLogicEquivClean
orms["pvkt_wrong_student_hit"] = PVKTWrongStudentHit
orms["pvkt_logic_equiv"] = PVKTLogicEquiv
orms["pvkt_logic_clean"] = PVKTLogicClean
orms["pvkt_logic_clean_final"] = PVKTLogicCleanFinal
orms["pvkt_logic_clean_consistency"] = PVKTLogicCleanConsistency
orms["pvkt_logic_clean_student_bonus"] = PVKTLogicCleanStudentBonus
orms["pvkt_logic_clean_copy_reference"] = PVKTLogicCleanCopyReferencePenalty
orms["pvkt_anti_shortcut"] = PVKTAntiShortcut

_patch_swift_grpo_learnability_defaults()
_patch_swift_grpo_eval_temperature()
