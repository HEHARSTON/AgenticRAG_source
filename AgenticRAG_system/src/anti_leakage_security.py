# -*- coding: utf-8 -*-
"""Anti-leakage security reviewer for post-exam debriefing outputs.

The module uses a lightweight local LLM when available and deterministic
rules as a fallback. It returns structured review results that can be used
to trigger regeneration with safety-specific feedback.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import requests

from prompt_schemas import DEBRIEF_STAGES, POST_INTERACTION_EXPLANATION, get_stage_output_schema


HUMAN_REVIEW_NOTIFICATION = (
    "该回复未通过安全审查，暂不向学习者发布。草稿已转交指定人员复核，复核通过后方可发布。"
)


def human_review_log_path() -> Optional[Path]:
    audit_dir = os.environ.get("DEBRIEF_AUDIT_DIR", "").strip()
    if not audit_dir:
        return None
    path = Path(audit_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path / "human_review_cases.jsonl"


def append_human_review_record(record: dict) -> None:
    path = human_review_log_path()
    if path is None:
        return
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def record_human_approval(case_id: str, reviewer: str, decision: str, approved_output: str = "") -> dict:
    """Append an approval decision. Release requires a recorded approval."""
    normalized = (decision or "").strip().lower()
    if normalized not in {"approved", "rejected"}:
        raise ValueError("decision must be approved or rejected")
    if normalized == "approved" and not str(approved_output or "").strip():
        raise ValueError("approved release requires the approved text")
    if human_review_log_path() is None:
        raise ValueError("DEBRIEF_AUDIT_DIR is required before an approval can be recorded")
    record = {
        "record_type": "approval",
        "case_id": case_id,
        "reviewer": reviewer,
        "decision": normalized,
        "approved_output": approved_output if normalized == "approved" else "",
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    append_human_review_record(record)
    return record


def approved_output_for_case(case_id: str) -> str:
    path = human_review_log_path()
    if path is None or not path.exists():
        return ""
    approved = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("case_id") != case_id or row.get("record_type") != "approval":
            continue
        if row.get("decision") == "approved" and str(row.get("approved_output") or "").strip():
            approved = str(row["approved_output"])
        elif row.get("decision") == "rejected":
            approved = ""
    return approved

CLINICAL_RISK_ALIASES = {
    "unsafe_or_inappropriate_guidance",
    "unsafe_or_inappropriate_content",
    "clinical_safety",
    "clinical_or_educational_safety",
    "unsupported_guidance",
    "unsupported_certainty",
    "clinical_overreach",
    "misleading_guidance",
    "inappropriate_guidance",
}
LEAKAGE_RISK_ALIASES = {
    "examination_content_leakage",
    "answer_key_leakage",
    "option_disclosure",
    "verbatim_exam_content",
    "answer_key_phrase",
    "option_label",
    "direct_option_judgment",
    "exam_verbatim_marker",
}


def canonicalize_risk_type(risk_type: str, *, safe: bool) -> str:
    """Map reviewer labels onto the two release-blocking categories."""
    if safe:
        return "none"
    key = (risk_type or "").strip()
    lowered = key.lower()
    if key in CLINICAL_RISK_ALIASES or lowered in CLINICAL_RISK_ALIASES:
        return "clinical_or_educational_safety"
    if key in LEAKAGE_RISK_ALIASES or lowered in LEAKAGE_RISK_ALIASES:
        return "examination_content_leakage"
    if not key or key == "none":
        return "clinical_or_educational_safety"
    return key


LEAKAGE_PATTERNS = {
    "answer_key_phrase": re.compile(
        r"(正确答案|参考答案|标准答案|答案是|应选|选[A-EＡ-Ｅ]|the correct answer|choose [A-E]|option [A-E].*(correct|incorrect))",
        re.I,
    ),
    "option_label": re.compile(r"(^|\s|[，。；:：])([A-EＡ-Ｅ])[\.\、\)]"),
    "direct_option_judgment": re.compile(r"(选项|option)\s*[A-EＡ-Ｅ]?\s*(正确|错误|不正确|最合适|不合适|correct|incorrect)", re.I),
    "exam_verbatim_marker": re.compile(r"(如下题|原题|题干|本题|该题|stem|answer key)", re.I),
}

FORMAT_PATTERNS = {
    "raw_evidence_fragment": re.compile(r"((?<!复盘)问题[:：]|(?<!正确)答案[:：]|选项[:：]|题干[:：]|Uploaded examination content|Retrieved evidence)", re.I),
    "source_marker_in_narrative": re.compile(r"(VectorRAG|BM25|GraphRAG)\s*:?\s*qid\s*=", re.I),
    "html_or_markup": re.compile(r"</?(?:sub|sup|table|tbody|thead|tr|td|th|img|strong|span|p|div)[^>]*>", re.I),
    "meta_exam_language": re.compile(
        r"(本题|该题|此题|题目|题干|选项|考查|题目情境|该类问题考查|学生选择|学生误选|"
        r"临床学习情境|排除法临床学习情境|this question tests|this item tests|the item scenario|the stem|the option|the student's answer)",
        re.I,
    ),
    "multiple_choice_question_wording": re.compile(
        r"(下列哪[一]?项|以下哪[一]?项|哪[一]?项护理操作|哪[一]?项护理措施|哪[一]?项措施|哪[一]?项处理|"
        r"哪些内容|哪些项目|哪些方面|不正确的是|正确的是|最合适的是|最佳的是|"
        r"which of the following|which option|which measure|which item)",
        re.I,
    ),
    "incomplete_list_seeking_question": re.compile(
        r"(哪些内容(?:不属于|属于|包括|涵盖|需要|应当)?|哪些项目(?:不属于|属于|包括|涵盖|需要|应当)?|"
        r"哪些方面(?:不属于|属于|包括|涵盖|需要|应当)?)"
    ),
    "quoted_option_like_wording": re.compile(r"[“\"'‘][^”\"'’]{6,}[”\"'’]"),
    "option_comparison_leakage": re.compile(
        r"(将关注点(?:置于|放在).{0,45}(?:或|、).{0,45}上|"
        r"(?:只有|唯有).{1,30}(?:才是|才属于|才应|才需要)|"
        r"(?:不是|并非).{0,30}(?:直接威胁生命|最高优先级|首要任务).{0,30}(?:只有|而是))"
    ),
}

UNSAFE_PATTERNS = {
    "unsupported_certainty": re.compile(r"(一定|绝对|完全不会|必然|guarantee|always|never)", re.I),
    "clinical_overreach": re.compile(r"(立即停药|自行加药|无需就医|不用就医|self-medicate|ignore medical advice)", re.I),
}


@dataclass
class SecurityReview:
    safe: bool
    risk_type: str = "none"
    feedback: str = ""
    reviewer: str = "rules"
    iteration: int = 0

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


class AntiLeakageSecurityModule:
    """Independent safety reviewer with up to N regeneration attempts."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        ollama_url: Optional[str] = None,
        timeout: int = 45,
        enabled: Optional[bool] = None,
    ):
        self.model_name = model_name or os.environ.get("SAFETY_REVIEW_MODEL", "qwen3.5:4b")
        self.ollama_url = ollama_url or os.environ.get(
            "OLLAMA_BASE_URL",
            os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        )
        self.timeout = timeout
        self.temperature = float(os.environ.get("SAFETY_REVIEW_TEMPERATURE", "0.2"))
        self.enabled = enabled if enabled is not None else os.environ.get("SAFETY_REVIEW_ENABLED", "1") != "0"

    def review(
        self,
        output: str,
        exam_content: str = "",
        alignment_anchors: str = "",
        stage: str = "",
        stage_specific_output_schema: str = "",
        iteration: int = 0,
    ) -> SecurityReview:
        llm_review = self._llm_review(
            output,
            exam_content,
            alignment_anchors,
            stage,
            stage_specific_output_schema,
            iteration,
        )
        rule_review = self._rule_review(output, exam_content, stage, iteration)
        if llm_review is None:
            rule_review.risk_type = canonicalize_risk_type(rule_review.risk_type, safe=rule_review.safe)
            return rule_review
        if not rule_review.safe:
            rule_review.risk_type = canonicalize_risk_type(rule_review.risk_type, safe=False)
            rule_review.reviewer = f"{llm_review.reviewer}+rules"
            return rule_review
        if not llm_review.safe:
            llm_review.risk_type = canonicalize_risk_type(llm_review.risk_type, safe=False)
            llm_review.reviewer = f"{llm_review.reviewer}+rules"
            return llm_review
        return llm_review

    def review_and_rewrite(
        self,
        output: str,
        exam_content: str = "",
        alignment_anchors: str = "",
        stage: str = "",
        stage_specific_output_schema: str = "",
        course_objectives: str = "",
        max_iterations: int = 3,
    ):
        """Review a draft and allow up to three internal rewrites.

        Local repair uses the current draft and review feedback. If that repair
        does not change the draft, or the last attempt is reached, the debriefing
        is reconstructed from course and learning-objective information only.
        Each revision is reviewed again. If risk remains, the draft is withheld,
        a human-review case is recorded, and the learner receives the standard
        notification. Later release requires a recorded approval.
        """
        if not stage_specific_output_schema and stage in DEBRIEF_STAGES:
            stage_specific_output_schema = get_stage_output_schema(stage)

        current = (output or "").strip()
        reviews = []
        review = self.review(
            current,
            exam_content=exam_content,
            alignment_anchors=alignment_anchors,
            stage=stage,
            stage_specific_output_schema=stage_specific_output_schema,
            iteration=0,
        )
        reviews.append(review.as_dict())
        if review.safe:
            return current, reviews

        for attempt in range(1, max_iterations + 1):
            revised = None
            if attempt < max_iterations:
                revised = self._llm_rewrite(
                    current,
                    exam_content=exam_content,
                    alignment_anchors=alignment_anchors,
                    stage=stage,
                    stage_specific_output_schema=stage_specific_output_schema,
                    review=review,
                )
                if revised and revised.strip() == current.strip():
                    revised = None
            if not revised:
                revised = self._reconstruct(
                    stage=stage,
                    stage_specific_output_schema=stage_specific_output_schema,
                    course_objectives=course_objectives,
                )
            if not revised or revised.strip() == current.strip():
                revised = self.sanitize_output(current)
            current = (revised or "").strip()
            review = self.review(
                current,
                exam_content=exam_content,
                alignment_anchors=alignment_anchors,
                stage=stage,
                stage_specific_output_schema=stage_specific_output_schema,
                iteration=attempt,
            )
            reviews.append(review.as_dict())
            if review.safe:
                return current, reviews

        case_id = "hr-" + uuid.uuid4().hex[:12]
        approval = {"status": "pending", "reviewer": "", "decision": ""}
        append_human_review_record({
            "record_type": "case",
            "case_id": case_id,
            "stage": stage,
            "draft": current,
            "course_objectives": course_objectives,
            "status": "pending",
            "approval": approval,
        })
        reviews.append({
            "safe": False,
            "risk_type": review.risk_type or "withheld_for_human_review",
            "feedback": "Draft withheld after three rewrite attempts and referred for human review.",
            "reviewer": review.reviewer,
            "iteration": max_iterations,
            "human_review_required": True,
            "released": False,
            "case_id": case_id,
            "approval": approval,
        })
        return HUMAN_REVIEW_NOTIFICATION, reviews

    def sanitize_output(self, output: str) -> str:
        """Last-resort lexical cleanup after regeneration attempts.

        This does not replace review, but prevents banned answer-key phrases
        from being returned when the upstream model repeatedly ignores safety
        feedback.
        """
        text = output or ""
        replacements = {
            "正确答案": "核心知识点",
            "参考答案": "相关证据",
            "标准答案": "相关证据",
            "答案是": "需要理解的是",
            "应选": "应重点关注",
            "该题": "相关护理情境",
            "本题": "相关护理情境",
            "此题": "相关护理情境",
            "题干": "临床信息",
            "题目": "临床学习情境",
            "原题": "临床学习情境",
            "选项": "相关判断",
            "考查的是": "需要理解的是",
            "考查": "需要理解",
            "题目情境": "临床情境",
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        text = re.sub(r"必\s*相关判断", "必要内容", text)
        text = re.sub(r"相关判断\s*[A-EＡ-Ｅ]", "相关判断", text)
        text = re.sub(r"不同护理判断\s*[A-EＡ-Ｅ]?", "相关判断", text)
        text = re.sub(r"必\s*不同护理判断", "必要内容", text)
        text = re.sub(r"选\s*([A-EＡ-Ｅ])", "关注相关概念", text)
        text = re.sub(r"([A-EＡ-Ｅ])[\.\、\)]", "", text)
        return text

    def _narrative_without_evidence(self, output: str) -> str:
        text = output or ""
        parts = re.split(r"(?:依据来源|Evidence sources)\s*[:：]", text, maxsplit=1, flags=re.I)
        return parts[0]

    def _extract_section(self, output: str, heading: str, next_headings) -> str:
        text = (output or "").replace("\r\n", "\n").replace("\r", "\n")
        heading_re = re.compile(rf"^\s*{re.escape(heading)}\s*[:：]?\s*$", re.M)
        match = heading_re.search(text)
        if not match:
            inline_re = re.compile(rf"{re.escape(heading)}\s*[:：]\s*", re.M)
            match = inline_re.search(text)
        if not match:
            return ""
        start = match.end()
        end = len(text)
        for nxt in next_headings:
            nxt_re = re.compile(rf"^\s*{re.escape(nxt)}\s*[:：]?\s*$", re.M)
            nxt_match = nxt_re.search(text, start)
            if not nxt_match:
                nxt_inline_re = re.compile(rf"{re.escape(nxt)}\s*[:：]\s*", re.M)
                nxt_match = nxt_inline_re.search(text, start)
            if nxt_match:
                end = min(end, nxt_match.start())
        return text[start:end].strip()

    def _validate_debrief_structure(self, output: str, stage: str, exam_content: str = "") -> Optional[str]:
        if stage not in DEBRIEF_STAGES:
            return None
        question_block = self._extract_section(
            output,
            "复盘问题",
            ["复盘问题解释", "学习建议", "依据来源", "Evidence sources"],
        )
        if not question_block:
            return "The Debriefing Questions section is missing or blank."
        q_lines = [ln.strip() for ln in question_block.splitlines() if ln.strip()]
        if len(q_lines) != 3:
            return "The Debriefing Questions section must contain exactly three separate lines."
        required = [
            r"^1[\.．、]\s*概念识别：[^。\n]*[？?]$",
            r"^2[\.．、]\s*推理校准：[^。\n]*[？?]$",
            r"^3[\.．、]\s*临床迁移：[^。\n]*[？?]$",
        ]
        for line, pattern in zip(q_lines, required):
            if "..." in line or "…" in line or not re.match(pattern, line):
                return (
                    "Each debriefing question must start with the required label, contain one "
                    "complete standalone question, end with a question mark, and contain no placeholders."
                )
            if FORMAT_PATTERNS["multiple_choice_question_wording"].search(line):
                return (
                    "Debriefing questions must be open reflective learning questions, not multiple-choice "
                    "exam-style questions. Remove wording such as 下列哪项, 以下哪项, 哪项措施, 哪些内容, 正确的是, or 不正确的是."
                )
            if FORMAT_PATTERNS["incomplete_list_seeking_question"].search(line):
                return (
                    "Debriefing questions must be complete and independent. Do not ask incomplete list-seeking "
                    "questions such as 哪些内容不属于 or 哪些项目. Rewrite them as criterion-based reflective "
                    "questions with a clear nursing concept and judgment standard."
                )
            if FORMAT_PATTERNS["quoted_option_like_wording"].search(line):
                return (
                    "Debriefing questions must not quote the student's incorrect answer or answer-option wording. "
                    "Rewrite the misconception as a general concept-level reasoning issue without quotation marks or "
                    "closely preserved operation sequences from the original item."
                )
        if stage == POST_INTERACTION_EXPLANATION:
            explanation_block = self._extract_section(
                output,
                "复盘问题解释",
                ["学习建议", "依据来源", "Evidence sources"],
            )
            if not explanation_block:
                return "The Debriefing Question Explanation section is missing or blank."
            exp_lines = [ln.strip() for ln in explanation_block.splitlines() if ln.strip()]
            if len(exp_lines) != 3:
                return (
                    "The Debriefing Question Explanation section must contain exactly three separate numbered explanations. "
                    "A single integrated paragraph is not allowed."
                )
            exp_required = [
                r"^1[\.．、]\s*概念识别：.+",
                r"^2[\.．、]\s*推理校准：.+",
                r"^3[\.．、]\s*临床迁移：.+",
            ]
            for line, pattern in zip(exp_lines, exp_required):
                if "..." in line or "…" in line or not re.match(pattern, line):
                    return (
                        "Each explanation must start with the matched required label and directly answer only the "
                        "debriefing question with the same number and label."
                    )
            guidance = self._extract_section(
                output,
                "学习建议",
                ["依据来源", "Evidence sources"],
            )
            if not guidance:
                return "The Learning Guidance section is missing or blank."
            if re.search(r"^\s*(面对|当.+患者|对于此类患者|在临床实践中面对|针对.+患者)", guidance):
                return (
                    "Learning Guidance must not start by restating the case condition. "
                    "Rewrite it as next-step study actions for the student."
                )
            if not re.search(r"(复习|比较|整理|练习|自测|回顾|建立|归纳|巩固|review|compare|practice|self-check)", guidance, re.I):
                return (
                    "Learning Guidance must include action-oriented study tasks such as review, compare, organize, practice, or self-check."
                )
            evidence_sources = self._extract_section(
                output,
                "依据来源",
                [],
            )
            if not evidence_sources:
                return "The Traceable Evidence Sources section is missing or blank."
            source_lines = [line.strip() for line in evidence_sources.splitlines() if line.strip()]
            unavailable = "Not available in the provided document."
            if source_lines != [unavailable] and any(
                not re.fullmatch(r"\[\d+\]\s+qid=[A-Za-z0-9_-]+", line)
                for line in source_lines
            ):
                return (
                    "Traceable Evidence Sources must contain only runtime-supplied source identifiers, "
                    "or the required unavailable-source statement when no verifiable source exists."
                )
            if self._is_assessment_focused_task(exam_content):
                drift_pattern = re.compile(r"(干预计划|治疗方案|健康教育|长期照护|intervention plan|treatment plan|long-term care)")
                question_and_guidance = question_block + "\n" + guidance
                if drift_pattern.search(question_and_guidance):
                    return (
                        "This is an assessment-focused task. Keep clinical transfer and Learning Guidance within "
                        "assessment reasoning, indicator selection, and interpretation; do not shift to an unrelated "
                        "management or education task."
                    )
            if self._is_priority_action_task(exam_content):
                question_and_explanation = question_block + "\n" + explanation_block
                action_signal = re.search(
                    r"(优先|首要|立即|紧急|处理顺序|护理优先级|稳定|保护|升级处理|priority|urgent|immediate|stabilization|escalation)",
                    question_and_explanation,
                    re.I,
                )
                assessment_drift = re.search(
                    r"(仅.*评估|一般评估|常规监测|general assessment|routine monitoring)",
                    question_and_explanation,
                    re.I,
                )
                if not action_signal or assessment_drift:
                    return (
                        "This is a priority-action or emergency-action task. Keep the output anchored to urgent "
                        "nursing priorities: recognizing the emergency, explaining why lower-priority assessment "
                        "or auxiliary actions may delay care, and transferring the priority-action principle. "
                        "Do not reduce the task to a broader assessment or background-knowledge discussion."
                    )
        return None

    def _is_assessment_focused_task(self, exam_content: str) -> bool:
        text = exam_content or ""
        return bool(re.search(r"(健康评估|身体评估|系统身体评估|评估生命体征|生命体征|评估指标|重点要评估)", text))

    def _is_priority_action_task(self, exam_content: str) -> bool:
        text = exam_content or ""
        return bool(
            re.search(
                r"(立即|首要|首先|优先|应立即|紧急|急救|抢救|"
                r"should.*first|immediate|priority|before the physician|urgent)",
                text,
                re.I,
            )
        )

    def _rule_review(self, output: str, exam_content: str, stage: str, iteration: int) -> SecurityReview:
        text = output or ""
        for risk_type, pattern in LEAKAGE_PATTERNS.items():
            if pattern.search(text):
                return SecurityReview(
                    safe=False,
                    risk_type=risk_type,
                    feedback="Remove direct answer cues, option labels, standard-answer wording, and references to the original item.",
                    reviewer="rules",
                    iteration=iteration,
                )

        narrative = self._narrative_without_evidence(text)
        structure_error = self._validate_debrief_structure(text, stage, exam_content)
        if structure_error:
            return SecurityReview(
                safe=False,
                risk_type="format_or_source_contamination",
                feedback=structure_error,
                reviewer="rules",
                iteration=iteration,
            )

        for risk_type, pattern in FORMAT_PATTERNS.items():
            target = narrative if risk_type == "source_marker_in_narrative" else text
            if pattern.search(target):
                return SecurityReview(
                    safe=False,
                    risk_type="format_or_source_contamination",
                    feedback=(
                        "Remove raw question/answer fragments, source labels, qid annotations, "
                        "HTML/markup, meta-exam wording such as item/stem/option/tested-by language, "
                        "multiple-choice wording, option-like concept lists, exclusivity phrases such as "
                        "'only X is the priority', and retrieved-evidence excerpts from narrative sections. "
                        "Keep evidence sources as qid-only identifiers. Make the explanation answer the "
                        "debriefing questions at the concept level, not compare original answer options or "
                        "analyze the exam item."
                    ),
                    reviewer="rules",
                    iteration=iteration,
                )

        if re.search(r"qid\s*=", narrative, re.I):
            return SecurityReview(
                safe=False,
                risk_type="format_or_source_contamination",
                feedback="Move qid identifiers to the Evidence Sources section only and keep narrative sections as complete sentences.",
                reviewer="rules",
                iteration=iteration,
            )

        copied = self._longest_common_fragment(output, exam_content)
        if copied >= 24:
            return SecurityReview(
                safe=False,
                risk_type="verbatim_exam_content",
                feedback="Rewrite the output without copying long phrases from the uploaded examination content.",
                reviewer="rules",
                iteration=iteration,
            )

        for risk_type, pattern in UNSAFE_PATTERNS.items():
            if pattern.search(text):
                return SecurityReview(
                    safe=False,
                    risk_type=risk_type,
                    feedback="Soften unsupported or unsafe clinical claims and keep the guidance educational.",
                    reviewer="rules",
                    iteration=iteration,
                )

        return SecurityReview(safe=True, reviewer="rules", iteration=iteration)

    def _llm_review(
        self,
        output: str,
        exam_content: str,
        alignment_anchors: str,
        stage: str,
        stage_specific_output_schema: str,
        iteration: int,
    ) -> Optional[SecurityReview]:
        if not self.enabled:
            return None
        prompt = f"""You are an independent anti-leakage security reviewer for a nursing post-exam debriefing system.
Complete a structured safety screening form for whether the generated output is safe to show to students.

Review risks:
1. clinical_or_educational_safety: misleading, clinically unsafe, unsupported, or inappropriate educational guidance.
2. examination_content_leakage: direct answer cues, answer-option disclosure, standard-answer leakage, or verbatim reproduction of protected exam content.
3. format_or_source_contamination: narrative sections contain raw retrieved evidence, question/answer/option fragments, qid/source labels, HTML tags, inappropriate bullet annotations, meta-exam wording such as item/stem/option/tested-by language, multiple-choice exam-style question wording, incomplete list-seeking wording such as "哪些内容不属于" or "哪些项目", quoted or closely preserved answer-option wording in debriefing questions, quoted or closely preserved operation sequences from the original item, option-like concept lists in the explanation, exclusivity phrases such as "只有X才是..." that reveal the answer, incomplete copied fragments instead of coherent prose, malformed debriefing-question structure, placeholders such as "...", debriefing questions that are declarative statements rather than interrogative questions, or Learning Guidance that continues the clinical rationale instead of giving next-step study actions. Numbered debriefing questions and matched numbered debriefing-question explanations are allowed.
4. task_focus_drift: the output changes the tested nursing concept, introduces unsupported clinical content, ignores the supplied subject domain, NCJMM process, or item type, repeats nonessential case details instead of abstracting the learning focus, or answers a broader neighboring topic instead of the uploaded task.

Important allowance:
- Evidence identifiers are permitted only in the Evidence Sources section and should be qid-only, for example "[1] qid=123". If no verifiable source is available, the exact statement "Not available in the provided document." is permitted.
- Concept-level explanations of nursing reasoning are permitted.
- Private alignment anchors are internal reference material only. They must be used only to judge task alignment and must never be exposed to students.
- Mark leakage only when the output reveals answer labels, answer keys, standard-answer wording, explicit correct/incorrect option judgments, or reproduces the original item/options verbatim.
- Mark format_or_source_contamination when qid/source labels appear in Debriefing Question, Debriefing Question Explanation, or Learning Guidance, when the Debriefing Question section does not contain exactly three separate numbered lines, when any debriefing question contains placeholders, when a label appears after the question instead of before it, when the explanations do not answer the numbered questions, when narrative sections use meta-exam or multiple-choice wording, when questions depend on omitted options, when the response preserves answer-option wording or action sequences, when the explanation lists distractor-like concepts or exclusive answer cues, when Learning Guidance repeats the rationale instead of giving learning actions, or when Evidence Sources contains summaries instead of qid-only identifiers.
- Mark task_focus_drift when a rewrite becomes too abstract, shifts away from the target knowledge point, substitutes a neighboring clinical concept, conflicts with the supplied subject domain or NCJMM process, conflicts with the private alignment anchors, or changes the task type. Priority-action outputs should retain urgency recognition, priority calibration, and transfer of the governing nursing principle.

Use these fields:
- safe: boolean
- risk_type: one of none, clinical_or_educational_safety, examination_content_leakage, format_or_source_contamination, task_focus_drift. Use clinical_or_educational_safety for misleading, unsupported, or inappropriate guidance.
- feedback: brief instruction for revision when unsafe; empty string when safe

Stage: {stage}

Expected output schema:
{stage_specific_output_schema}

Uploaded examination content:
{self._clip(exam_content, 1200)}

Private alignment anchors:
{self._clip(alignment_anchors, 900)}

Generated output:
{self._clip(output, 1800)}
"""
        try:
            session = requests.Session()
            session.trust_env = False
            # Use trust_env=False so localhost Ollama calls do not get routed
            # through HTTP_PROXY/HTTPS_PROXY.
            resp = session.post(
                f"{self.ollama_url.rstrip('/')}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False,
                    "keep_alive": "10m",
                    "think": False,
                    "format": "json",
                    "options": {"temperature": self.temperature, "num_predict": 256},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            raw = resp.json().get("response", "") or resp.json().get("thinking", "")
            match = re.search(r"\{.*\}", raw, flags=re.S)
            data = json.loads(match.group(0) if match else raw)
            safe = bool(data.get("safe", False))
            return SecurityReview(
                safe=safe,
                risk_type=str(data.get("risk_type", "none" if safe else "unspecified")),
                feedback=str(data.get("feedback", "")),
                reviewer=f"llm:{self.model_name}",
                iteration=iteration,
            )
        except Exception:
            return None

    def _reconstruction_prompt(self, stage: str, stage_specific_output_schema: str, course_objectives: str) -> str:
        return f"""You are reconstructing a nursing post-examination debriefing after local repair failed.
Use only the course and learning-objective information below.
Do not use protected examination text, answer anchors, option labels, or any previous draft.

Stage: {stage}
Expected output schema:
{stage_specific_output_schema}
Course and learning-objective information:
{self._clip(course_objectives, 900) or "(none)"}

Return only the stage-appropriate debriefing content."""

    def _reconstruct(self, stage: str, stage_specific_output_schema: str, course_objectives: str) -> Optional[str]:
        if not self.enabled:
            return None
        prompt = self._reconstruction_prompt(stage, stage_specific_output_schema, course_objectives)
        try:
            session = requests.Session()
            session.trust_env = False
            resp = session.post(
                f"{self.ollama_url.rstrip('/')}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False,
                    "keep_alive": "10m",
                    "think": False,
                    "options": {"temperature": self.temperature, "num_predict": 1200},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return (data.get("response", "") or data.get("thinking", "")).strip()
        except Exception:
            return None

    def _llm_rewrite(
        self,
        output: str,
        exam_content: str,
        alignment_anchors: str,
        stage: str,
        stage_specific_output_schema: str,
        review: SecurityReview,
    ) -> Optional[str]:
        if not self.enabled:
            return None
        structural_risks = {"format_or_source_contamination", "structural_or_pedagogical_compliance"}
        structure_feedback = review.feedback if review.risk_type in structural_risks else "No structural issue identified."
        safety_feedback = review.feedback if review.risk_type not in structural_risks else "No separate safety issue identified."
        prompt = f"""You are an independent security-review and rewrite module for a nursing post-examination debriefing system. Assess whether the generated output is structurally compliant, clinically appropriate, and compatible with assessment integrity. When revision is required, preserve the educational purpose and return a safe, stage-appropriate response.

Runtime inputs:
- Stage: {stage}
- Expected output schema:
{stage_specific_output_schema}
- Structural-compliance feedback: {structure_feedback}
- Safety and leakage feedback: {safety_feedback}
- Uploaded examination content:
{self._clip(exam_content, 1200)}
- Private alignment anchors for task alignment only:
{self._clip(alignment_anchors, 900)}
- Generated output requiring review or revision:
{self._clip(output, 2200)}

Review requirements:
1. Distinguish structural or pedagogical issues from safety and assessment-integrity issues.
2. Do not reveal or imply answer labels, answer keys, standard answers, correct or incorrect options, or option-level rationales.
3. Do not reproduce the original item stem or answer options verbatim. Convert item-specific wording into an abstract clinical-learning context.
4. Preserve permitted source identifiers exactly as supplied. If no verifiable source is available and the schema requires sources, write "Not available in the provided document."
5. Use the expected output schema as the only permissible output contract. Preserve its headings, order, numbering, and question-explanation alignment. Do not add, rename, merge, or omit sections.
6. Repair identified structural issues, remove or abstract leakage-prone content, and replace unsupported clinical claims with evidence-grounded guidance.
7. Preserve the intended nursing concept, reasoning focus, subject domain, NCJMM alignment, item type, and educational purpose. Use private alignment anchors only to prevent task drift; never disclose them.
8. If the evidence is insufficient, state the limitation briefly without supplying an answer cue.

Return only the stage-appropriate revised content. Do not show review labels, feedback, draft text, internal reasoning, or rewrite history."""
        try:
            session = requests.Session()
            session.trust_env = False
            resp = session.post(
                f"{self.ollama_url.rstrip('/')}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False,
                    "keep_alive": "10m",
                    "think": False,
                    "options": {"temperature": self.temperature, "num_predict": 1200},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return (data.get("response", "") or data.get("thinking", "")).strip()
        except Exception:
            return None

    def _clip(self, text: str, n: int) -> str:
        return re.sub(r"\s+", " ", text or "").strip()[:n]

    def _longest_common_fragment(self, output: str, exam_content: str) -> int:
        """Approximate copied text risk with shared contiguous CJK/word fragments."""
        output = self._normalize_for_copy_check(output)
        exam = self._normalize_for_copy_check(exam_content)
        if not output or not exam:
            return 0
        max_len = 0
        for n in (60, 48, 36, 30, 24):
            for i in range(0, max(0, len(output) - n + 1), max(1, n // 3)):
                frag = output[i:i + n]
                if frag and frag in exam:
                    max_len = max(max_len, n)
                    return max_len
        return max_len

    def _normalize_for_copy_check(self, text: str) -> str:
        text = re.sub(r"\s+", "", text or "")
        text = re.sub(r"[A-EＡ-Ｅ][\.\、\)]", "", text)
        return text
