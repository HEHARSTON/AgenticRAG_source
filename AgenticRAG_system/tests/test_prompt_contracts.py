from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anti_leakage_security import AntiLeakageSecurityModule  # noqa: E402
from prompt_schemas import get_stage_output_schema  # noqa: E402


QUESTIONS = """复盘问题：
1. 概念识别：如何识别关键护理风险？
2. 推理校准：如何比较不同护理措施的优先级？
3. 临床迁移：如何将判断原则用于相似情境？"""

FULL_DEBRIEF = """复盘问题：
1. 概念识别：如何识别关键护理风险？
2. 推理校准：如何比较不同护理措施的优先级？
3. 临床迁移：如何将判断原则用于相似情境？
复盘问题解释：
1. 概念识别：识别与患者安全直接相关的临床线索。
2. 推理校准：按照紧迫性和潜在伤害比较护理优先级。
3. 临床迁移：在相似情境中应用相同的风险判断原则。
学习建议：
建议复习风险识别原则，并练习护理优先级判断。
依据来源：
Not available in the provided document."""


def test_question_generation_contract() -> None:
    module = AntiLeakageSecurityModule(enabled=False)
    schema = get_stage_output_schema("debriefing_question_generation")
    assert "Recognize Cues" in schema
    assert "Prioritize Hypotheses" in schema
    assert "Evaluate Outcomes" in schema
    assert module._validate_debrief_structure(
        QUESTIONS,
        "debriefing_question_generation",
    ) is None


def test_post_interaction_contract() -> None:
    module = AntiLeakageSecurityModule(enabled=False)
    assert get_stage_output_schema("post_interaction_explanation")
    assert module._validate_debrief_structure(
        FULL_DEBRIEF,
        "post_interaction_explanation",
    ) is None
