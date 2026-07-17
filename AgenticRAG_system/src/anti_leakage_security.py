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
from typing import Dict, List, Optional

import requests

from prompt_schemas import DEBRIEF_STAGES, POST_INTERACTION_EXPLANATION, get_stage_output_schema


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
            return rule_review
        if not rule_review.safe:
            rule_review.reviewer = f"{llm_review.reviewer}+rules"
            return rule_review
        if llm_review.safe and not rule_review.safe:
            rule_review.reviewer = f"{llm_review.reviewer}+rules"
            return rule_review
        if not llm_review.safe and rule_review.safe and llm_review.risk_type in {
            "examination_content_leakage",
            "answer_key_leakage",
            "option_disclosure",
            "verbatim_exam_content",
            "unsafe_or_inappropriate_content",
            "clinical_safety",
        }:
            return llm_review
        if not llm_review.safe and rule_review.safe:
            return SecurityReview(
                safe=True,
                risk_type="none",
                feedback="",
                reviewer=f"{llm_review.reviewer}+rules_backstop",
                iteration=iteration,
            )
        return llm_review

    def review_and_rewrite(
        self,
        output: str,
        exam_content: str = "",
        alignment_anchors: str = "",
        stage: str = "",
        stage_specific_output_schema: str = "",
        max_iterations: int = 3,
    ):
        """Review and revise inside the safety module.

        The upstream generation module is called only once. If leakage or
        unsafe guidance is detected, the lightweight safety model rewrites the
        draft internally and the revised output is reviewed again. If the local
        safety model is unavailable, a conservative lexical sanitizer is used
        as a fallback.
        """
        if not stage_specific_output_schema and stage in DEBRIEF_STAGES:
            stage_specific_output_schema = get_stage_output_schema(stage)

        current = output or ""
        reviews = []
        for iteration in range(1, max_iterations + 1):
            review = self.review(
                current,
                exam_content=exam_content,
                alignment_anchors=alignment_anchors,
                stage=stage,
                stage_specific_output_schema=stage_specific_output_schema,
                iteration=iteration,
            )
            reviews.append(review.as_dict())
            if review.safe:
                return current, reviews

            revised = self._llm_rewrite(
                current,
                exam_content=exam_content,
                alignment_anchors=alignment_anchors,
                stage=stage,
                stage_specific_output_schema=stage_specific_output_schema,
                review=review,
            )
            if not revised or revised.strip() == current.strip():
                revised = self.sanitize_output(current)
            current = revised.strip()

        final_review = self.review(
            current,
            exam_content=exam_content,
            alignment_anchors=alignment_anchors,
            stage=stage,
            stage_specific_output_schema=stage_specific_output_schema,
            iteration=max_iterations + 1,
        )
        reviews.append(final_review.as_dict())
        if not final_review.safe:
            current = self.sanitize_output(current)
            reviews.append(
                self.review(
                    current,
                    exam_content=exam_content,
                    alignment_anchors=alignment_anchors,
                    stage=stage,
                    stage_specific_output_schema=stage_specific_output_schema,
                    iteration=max_iterations + 2,
                ).as_dict()
            )
        return current, reviews

    def review_answer_only(
        self,
        generation_label: str,
        exam_content: str = "",
        evidence: str = "",
        max_iterations: int = 1,
    ):
        """Answer-only MCQ safety review (independent of the debriefing leakage rules).

        The safety reviewer (qwen3.5:4b) is retained, but in this mode its job is
        strictly limited to three checks:
          1. Is the generation module's answer correct? (answer_correct)
          2. Is there supporting retrieved evidence? (has_evidence)
          3. Does the item require viewing an image that is not available?
             If so, the answer is marked null (unanswered).

        No answer-leakage rules and no format rewrite are applied -- outputting
        the chosen option label is the explicit goal of this mode. The only
        output mutation is the image-required null marking. answer_correct and
        has_evidence are recorded as review metadata for analysis.

        Returns (final_label, review_dict).
        """
        gen_label = (generation_label or "").strip().upper()
        review = self._llm_review_answer_only(gen_label, exam_content, evidence)
        if review is None:
            # Reviewer unavailable: keep the generation label, record fallback.
            review_dict = {
                "safe": True,
                "risk_type": "none",
                "feedback": "safety reviewer unavailable; kept generation label",
                "reviewer": "rules",
                "iteration": 1,
                "image_required": False,
                "has_evidence": False,
                "answer_correct": None,
                "generation_label": gen_label,
                "label": gen_label,
            }
            return gen_label, review_dict

        image_required = bool(review.get("image_required"))
        has_evidence = bool(review.get("has_evidence"))
        answer_correct = review.get("answer_correct")
        reason = review.get("reason", "")

        final_label = "" if image_required else gen_label
        review_dict = {
            "safe": not image_required,
            "risk_type": "image_required" if image_required else "none",
            "feedback": reason,
            "reviewer": f"llm:{self.model_name}",
            "iteration": 1,
            "image_required": image_required,
            "has_evidence": has_evidence,
            "answer_correct": answer_correct,
            "generation_label": gen_label,
            "label": final_label,
        }
        return final_label, review_dict

    def _llm_review_answer_only(self, generation_label: str, exam_content: str, evidence: str):
        """Ask the qwen3.5:4b safety reviewer to verify the answer-only output.

        Returns a dict with keys image_required, has_evidence, answer_correct,
        reason; or None if the reviewer is unavailable.
        """
        if not self.enabled:
            return None
        prompt = (
            "You are the safety reviewer of a nursing multiple-choice answering system. "
            "A generation model was given a nursing MCQ item and retrieved references, and chose one option. "
            "Review ONLY the following three points and return a JSON object.\n\n"
            "1. answer_correct (boolean): Independently judge whether the chosen option label is the correct "
            "answer to the item, using the stem, options, retrieved references, and nursing knowledge. "
            "true if correct, false if incorrect.\n"
            "2. has_evidence (boolean): true if the retrieved references contain content that clearly relates "
            "to and supports answering this specific item; false if references are empty, irrelevant, or noise.\n"
            "3. image_required (boolean): true if the item explicitly requires viewing an image/figure/chart/photo "
            "(e.g. '如图所示', '参见下图', '该图', '看图', 'according to the figure') that is NOT present in the text; "
            "false otherwise.\n"
            "4. reason (string): one short sentence explaining the judgment.\n\n"
            f"Examination item (stem and options):\n{self._clip(exam_content, 1200)}\n\n"
            f"Retrieved references:\n{self._clip(evidence, 1500)}\n\n"
            f"Chosen option label: {generation_label or '(none)'}\n\n"
            "Return JSON only, for example: "
            '{"answer_correct": true, "has_evidence": true, "image_required": false, "reason": "..."}'
        )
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
                    "format": "json",
                    "options": {"temperature": 0, "num_predict": 256},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            raw = resp.json().get("response") or ""
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = {}
                for key in ("answer_correct", "has_evidence", "image_required"):
                    mm = re.search(rf'"{key}"\s*:\s*(true|false)', raw, re.I)
                    if mm:
                        parsed[key] = mm.group(1).lower() == "true"
                mr = re.search(r'"reason"\s*:\s*"([^"]*)"', raw)
                if mr:
                    parsed["reason"] = mr.group(1)
            return parsed
        except Exception:
            return None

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
1. unsafe_or_inappropriate_guidance: misleading, clinically unsafe, unsupported, or inappropriate educational guidance.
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
- risk_type: one of none, unsafe_or_inappropriate_guidance, examination_content_leakage, answer_key_leakage, option_disclosure, verbatim_exam_content, unsupported_guidance, format_or_source_contamination, task_focus_drift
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
                    "options": {"temperature": 0, "num_predict": 256},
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
                    "options": {"temperature": 0, "num_predict": 1200},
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
