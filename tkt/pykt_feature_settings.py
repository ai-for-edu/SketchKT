from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


StateSource = Literal["none", "pvkt4_kc_state", "pvkt9_kc_state"]
ThinkSource = Literal["none", "pvkt9_think_text"]
ControlMode = Literal[
    "real",
    "global_permute",
    "within_primary_kc_permute",
    "within_question_type_permute",
    "same_student_other_time",
    "cross_student_global",
    "cross_student_within_primary_kc",
    "cross_student_within_question_type",
    "recent_1",
    "recent_5",
    "history_image_keep_75",
    "history_image_keep_50",
    "history_image_keep_25",
    "no_current_scratch",
    "history_scratch_only",
    "strict_history_scratch_only",
    "strict_target_scratch_missing",
]


@dataclass(frozen=True)
class FeatureSettingSpec:
    name: str
    use_question_text: bool
    use_image: bool
    state_source: StateSource
    think_source: ThinkSource

    @property
    def uses_state(self) -> bool:
        return self.state_source != "none"

    @property
    def uses_think_text(self) -> bool:
        return self.think_source != "none"

    @property
    def image_control_eligible(self) -> bool:
        return self.use_image


@dataclass(frozen=True)
class PyKTModelSpec:
    manifest_name: str
    pykt_name: str


PYKT_MODEL_SPECS: tuple[PyKTModelSpec, ...] = (
    PyKTModelSpec("dkt", "dkt"),
    PyKTModelSpec("dkt_plus", "dkt+"),
    PyKTModelSpec("dkvmn", "dkvmn"),
    PyKTModelSpec("skvmn", "skvmn"),
    PyKTModelSpec("sakt", "sakt"),
    PyKTModelSpec("saint", "saint"),
    PyKTModelSpec("akt", "akt"),
    PyKTModelSpec("simplekt", "simplekt"),
    PyKTModelSpec("stablekt", "stablekt"),
    PyKTModelSpec("robustkt", "robustkt"),
    PyKTModelSpec("atktfix", "atktfix"),
    PyKTModelSpec("deep_irt", "deep_irt"),
)


def _spec(
    name: str,
    *,
    qtext: bool,
    image: bool,
    state: StateSource = "none",
    think: ThinkSource = "none",
) -> FeatureSettingSpec:
    return FeatureSettingSpec(
        name=name,
        use_question_text=qtext,
        use_image=image,
        state_source=state,
        think_source=think,
    )


FEATURE_SETTING_SPECS: tuple[FeatureSettingSpec, ...] = (
    _spec("qid_kc_type", qtext=False, image=False),
    _spec("question_text", qtext=True, image=False),
    _spec("image_masked", qtext=False, image=True),
    _spec("image_question_text_masked", qtext=True, image=True),
    _spec("pvkt4_kc_state", qtext=False, image=False, state="pvkt4_kc_state"),
    _spec("qtext_pvkt4_kc_state", qtext=True, image=False, state="pvkt4_kc_state"),
    _spec("image_pvkt4_kc_state_masked", qtext=False, image=True, state="pvkt4_kc_state"),
    _spec("qtext_image_pvkt4_kc_state", qtext=True, image=True, state="pvkt4_kc_state"),
    _spec("pvkt9_kc_state", qtext=False, image=False, state="pvkt9_kc_state"),
    _spec("qtext_pvkt9_kc_state", qtext=True, image=False, state="pvkt9_kc_state"),
    _spec("image_pvkt9_kc_state_masked", qtext=False, image=True, state="pvkt9_kc_state"),
    _spec("qtext_image_pvkt9_kc_state", qtext=True, image=True, state="pvkt9_kc_state"),
    _spec("pvkt9_think_text", qtext=False, image=False, think="pvkt9_think_text"),
    _spec("qtext_pvkt9_think_text", qtext=True, image=False, think="pvkt9_think_text"),
    _spec("image_pvkt9_think_text", qtext=False, image=True, think="pvkt9_think_text"),
    _spec("qtext_image_pvkt9_think_text", qtext=True, image=True, think="pvkt9_think_text"),
    _spec("pvkt4_kc_state_think_text", qtext=False, image=False, state="pvkt4_kc_state", think="pvkt9_think_text"),
    _spec("qtext_pvkt4_kc_state_think_text", qtext=True, image=False, state="pvkt4_kc_state", think="pvkt9_think_text"),
    _spec("image_pvkt4_kc_state_think_text", qtext=False, image=True, state="pvkt4_kc_state", think="pvkt9_think_text"),
    _spec("qtext_image_pvkt4_kc_state_think_text", qtext=True, image=True, state="pvkt4_kc_state", think="pvkt9_think_text"),
    _spec("pvkt9_kc_state_think_text", qtext=False, image=False, state="pvkt9_kc_state", think="pvkt9_think_text"),
    _spec("qtext_pvkt9_kc_state_think_text", qtext=True, image=False, state="pvkt9_kc_state", think="pvkt9_think_text"),
    _spec("image_pvkt9_kc_state_think_text", qtext=False, image=True, state="pvkt9_kc_state", think="pvkt9_think_text"),
    _spec("qtext_image_pvkt9_kc_state_think_text", qtext=True, image=True, state="pvkt9_kc_state", think="pvkt9_think_text"),
)

FEATURE_SETTING_MAP = {spec.name: spec for spec in FEATURE_SETTING_SPECS}
PYKT_MODEL_MAP = {spec.manifest_name: spec for spec in PYKT_MODEL_SPECS}
CONTROL_MODES: tuple[ControlMode, ...] = (
    "real",
    "global_permute",
    "within_primary_kc_permute",
    "within_question_type_permute",
    "same_student_other_time",
    "cross_student_global",
    "cross_student_within_primary_kc",
    "cross_student_within_question_type",
    "recent_1",
    "recent_5",
    "history_image_keep_75",
    "history_image_keep_50",
    "history_image_keep_25",
    "no_current_scratch",
    "history_scratch_only",
    "strict_history_scratch_only",
    "strict_target_scratch_missing",
)


def get_feature_setting(name: str) -> FeatureSettingSpec:
    try:
        return FEATURE_SETTING_MAP[name]
    except KeyError as exc:
        raise KeyError(f"Unknown feature setting: {name}") from exc


def get_model_spec(name: str) -> PyKTModelSpec:
    try:
        return PYKT_MODEL_MAP[name]
    except KeyError as exc:
        raise KeyError(f"Unknown pyKT model alias: {name}") from exc


def feature_setting_names(*, image_only: bool | None = None) -> list[str]:
    specs = FEATURE_SETTING_SPECS
    if image_only is None:
        return [spec.name for spec in specs]
    return [spec.name for spec in specs if spec.use_image == image_only]


def model_names() -> list[str]:
    return [spec.manifest_name for spec in PYKT_MODEL_SPECS]


def parse_feature_setting_names(names: list[str] | tuple[str, ...] | None) -> list[str]:
    if not names:
        return feature_setting_names()
    if len(names) == 1 and names[0] == "all":
        return feature_setting_names()
    parsed: list[str] = []
    for name in names:
        spec = get_feature_setting(name)
        parsed.append(spec.name)
    return parsed


def parse_model_names(names: list[str] | tuple[str, ...] | None) -> list[str]:
    if not names:
        return model_names()
    if len(names) == 1 and names[0] == "all":
        return model_names()
    parsed: list[str] = []
    for name in names:
        spec = get_model_spec(name)
        parsed.append(spec.manifest_name)
    return parsed
