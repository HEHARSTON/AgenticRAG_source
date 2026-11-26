"""Canonical NEKG entity and relation schema.

The labels follow the curated schema used for extraction, refinement, and
graph retrieval: 13 entity types and 12 directed relation types.
"""

from __future__ import annotations

import re


ENTITY_TYPES = (
    "疾病",
    "症状体征",
    "并发症",
    "药物",
    "治疗",
    "护理技术",
    "护理诊断",
    "检查指标",
    "解剖生理",
    "病因危险因素",
    "人群特征",
    "健康教育",
    "名词解释",
)

RELATIONS = (
    "导致",
    "表现为",
    "风险因素",
    "主治",
    "预防",
    "禁忌",
    "适用于",
    "实施方法",
    "评估观察",
    "包含",
    "生理作用",
    "相关",
)

TERMINOLOGY_RELATION = "定义为"
ACCEPTED_RELATIONS = set(RELATIONS) | {TERMINOLOGY_RELATION}

_ENTITY_ALIASES = {
    "症状与体征": "症状体征",
    "症状/体征": "症状体征",
    "symptom/sign": "症状体征",
    "symptom": "症状体征",
    "sign": "症状体征",
    "disease": "疾病",
    "terminology": "名词解释",
    "病因与危险因素": "病因危险因素",
    "检查与指标": "检查指标",
    "解剖与生理": "解剖生理",
    "护理措施": "护理技术",
}

_RELATION_ALIASES = {
    "causes": "导致",
    "cause": "导致",
    "引起": "导致",
    "并发": "导致",
    "has manifestation": "表现为",
    "has_manifestation": "表现为",
    "manifestation": "表现为",
    "risk factor": "风险因素",
    "risk_factor": "风险因素",
    "危险因素": "风险因素",
    "treats": "主治",
    "treat": "主治",
    "治疗": "主治",
    "prevents": "预防",
    "prevent": "预防",
    "contraindicated": "禁忌",
    "contraindication": "禁忌",
    "applies to": "适用于",
    "applies_to": "适用于",
    "has method": "实施方法",
    "has_method": "实施方法",
    "assessed by": "评估观察",
    "assessed_by": "评估观察",
    "includes": "包含",
    "include": "包含",
    "physiological": "生理作用",
    "related to": "相关",
    "related_to": "相关",
    "有关": "相关",
    "defined as": "定义为",
    "definedas": "定义为",
    "definition of": "定义为",
    "definitionof": "定义为",
    "definition_of": "定义为",
    "定义为": "定义为",
}

_SYNONYMS = {
    "心衰": "心力衰竭",
    "妊娠糖尿病": "妊娠期糖尿病",
}

_GENERIC_TERMS = {
    "情况",
    "方法",
    "过程",
    "好处",
    "原因",
    "状态",
    "行为",
    "内容",
}

_TIME_OR_MEASURE = re.compile(
    r"(\d+\s*(分钟|小时|天|日|周|月|年|秒|℃|度|ml|mL|cm|mm|次)|"
    r"每\s*\d+|餐前|餐后|清晨|小时内|分钟后)"
)


def canonicalize_entity_type(value: str) -> str:
    text = re.sub(r"\s+", "", value or "")
    mapped = _ENTITY_ALIASES.get(text.lower(), _ENTITY_ALIASES.get(text, text))
    return mapped if mapped in ENTITY_TYPES else ""


def canonicalize_relation(value: str) -> str:
    text = re.sub(r"\s+", " ", (value or "").strip())
    compact = text.replace(" ", "").replace("_", "")
    mapped = _RELATION_ALIASES.get(text.lower(), _RELATION_ALIASES.get(compact, text))
    if mapped in ACCEPTED_RELATIONS:
        return mapped
    lowered = text.lower().replace("_", " ")
    alias = _RELATION_ALIASES.get(lowered, "")
    if alias in ACCEPTED_RELATIONS:
        return alias
    return text if text in ACCEPTED_RELATIONS else ""


def normalize_entity_name(value: str) -> str:
    text = re.sub(r"\s+", "", (value or "").strip())
    return _SYNONYMS.get(text, text)


def is_nonconceptual(value: str) -> bool:
    text = normalize_entity_name(value)
    if not text or text in _GENERIC_TERMS:
        return True
    if len(text) > 40:
        return True
    if re.fullmatch(r"[\d\W_]+", text):
        return True
    if _TIME_OR_MEASURE.search(text):
        return True
    if re.search(r"[。！？]", text) and len(text) > 18:
        return True
    return False


def refine_triple(item: dict) -> dict | None:
    """Harmonize one extracted triple before graph import.

    Invalid endpoints, self-loops, non-schema labels, and non-conceptual
    fragments are removed. Synonymous names listed in the extraction rules
    are consolidated.
    """
    if not isinstance(item, dict):
        return None
    subject = normalize_entity_name(str(item.get("subject") or ""))
    obj = normalize_entity_name(str(item.get("object") or ""))
    subject_type = canonicalize_entity_type(str(item.get("subject_type") or ""))
    object_type = canonicalize_entity_type(str(item.get("object_type") or ""))
    relation = canonicalize_relation(str(item.get("relation") or ""))
    if not subject or not obj or subject == obj:
        return None
    if is_nonconceptual(subject) or is_nonconceptual(obj):
        return None
    if subject_type not in ENTITY_TYPES or object_type not in ENTITY_TYPES or relation not in ACCEPTED_RELATIONS:
        return None
    return {
        "subject": subject,
        "subject_type": subject_type,
        "relation": relation,
        "object": obj,
        "object_type": object_type,
    }
