from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "knowledge_graph"))

from extract_nursing_knowledge import ExtractionClient, build_extraction_prompt  # noqa: E402
from nekg_schema import ENTITY_TYPES, RELATIONS, refine_triple  # noqa: E402


def test_extraction_client_passes_model_and_temperature() -> None:
    recorded = {}

    class FakeCompletions:
        def create(self, **kwargs):
            recorded.update(kwargs)
            message = SimpleNamespace(content="[]")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = object.__new__(ExtractionClient)
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    client.system = "system"
    client.temperature = 0.2

    result = client.chat("gpt-5.5", [{"role": "user", "content": "extract"}])

    assert result == "[]"
    assert recorded["model"] == "gpt-5.5"
    assert recorded["temperature"] == 0.2
    assert recorded["messages"][0]["role"] == "system"


def test_schema_has_thirteen_entity_types_and_twelve_relations() -> None:
    assert len(ENTITY_TYPES) == 13
    assert len(RELATIONS) == 12
    kept = refine_triple({
        "subject": "心衰",
        "subject_type": "疾病",
        "relation": "Causes",
        "object": "呼吸困难",
        "object_type": "症状与体征",
    })
    assert kept == {
        "subject": "心力衰竭",
        "subject_type": "疾病",
        "relation": "导致",
        "object": "呼吸困难",
        "object_type": "症状体征",
    }
    assert refine_triple({
        "subject": "肺炎",
        "subject_type": "疾病",
        "relation": "表现为",
        "object": "肺炎",
        "object_type": "疾病",
    }) is None
    assert refine_triple({
        "subject": "24小时内",
        "subject_type": "疾病",
        "relation": "导致",
        "object": "发热",
        "object_type": "症状体征",
    }) is None


def test_term_definition_is_kept_as_relation() -> None:
    prompt = build_extraction_prompt("source text")
    assert "定义为" in prompt
    assert "不建“定义为”边" not in prompt
    kept = refine_triple({
        "subject": "TermA",
        "subject_type": "名词解释",
        "relation": "defined as",
        "object": "ConceptB",
        "object_type": "疾病",
    })
    assert kept["relation"] == "定义为"
    assert len(RELATIONS) == 12
