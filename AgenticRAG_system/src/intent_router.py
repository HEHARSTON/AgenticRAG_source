# -*- coding: utf-8 -*-
"""Intent routing for the nursing post-exam debriefing workflow.

The router is intentionally lightweight and reproducible: rules decide the
retrieval pathway, while optional LLM assistance can rewrite complex inputs
into safer, debriefing-oriented subqueries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
from typing import Callable, Iterable, List, Optional

from prompt_schemas import DEBRIEF_STAGES


SIMPLE_DEBRIEFING = "simple_debriefing"
MULTI_HOP_DEBRIEFING = "multi_hop_debriefing"
NON_KB_QUERY = "non_kb_query"

HYBRID_TEXT = "hybrid_text"
HYBRID_GRAPH = "hybrid_graph"
BYPASS_RETRIEVAL = "bypass_retrieval"

RELATIONAL_CUES = (
    "风险", "危险因素", "导致", "引起", "有关", "相关", "并发症", "表现", "症状",
    "体征", "护理", "措施", "机制", "路径", "为什么", "如何", "优先", "评估",
    "诊断", "治疗", "禁忌", "依据", "联系", "区别", "分类", "包括",
)

NON_KB_CUES = (
    "你是谁", "你叫什么", "系统功能", "怎么使用", "如何使用", "帮助", "hello",
    "hi", "你好", "谢谢", "再见", "后台", "登录", "注册",
)

NURSING_CUES = (
    "护理", "护士", "患者", "病人", "症状", "体征", "诊断", "治疗", "药物",
    "评估", "并发症", "疾病", "感染", "导尿", "风险", "健康教育", "急救",
    "妇产", "儿科", "老年", "精神", "内科", "外科", "基础护理",
)

OPTION_LINE = re.compile(r"^\s*(?:[A-EＡ-Ｅ][\.\、\)]|[①②③④⑤]|选项\s*[A-E])")
QUESTION_SPLIT = re.compile(r"[。！？!?；;\n]+")


@dataclass
class RoutingResult:
    task_type: str
    retrieval_mode: str
    queries: List[str]
    graph_seeds: List[str]
    reason: str
    used_llm_decomposition: bool = False

    def as_dict(self):
        return asdict(self)


class IntentRouter:
    """Rule-based router with optional LLM-assisted subquery generation."""

    def __init__(self, max_subqueries: int = 4):
        self.max_subqueries = max_subqueries

    def route(
        self,
        *,
        text: str = "",
        document: str = "",
        image_text: str = "",
        history: str = "",
        learner_error: str = "",
        stage: str = "debriefing_question_generation",
        entity_linker: Optional[Callable[[str], Iterable[str]]] = None,
        llm=None,
        use_llm_decomposition: bool = True,
    ) -> RoutingResult:
        raw_document = "\n".join(x for x in [document, image_text] if x)
        clean = self._sanitize_exam_text(raw_document)
        query = self._compact(" ".join(x for x in [text, clean, history, learner_error] if x))

        if self._is_non_kb(query, stage):
            return RoutingResult(
                task_type=NON_KB_QUERY,
                retrieval_mode=BYPASS_RETRIEVAL,
                queries=[self._clip(query) or "general query"],
                graph_seeds=[],
                reason="administrative_or_non_debriefing_query",
            )

        seeds = self._link_entities(query, entity_linker)
        relational = self._has_relational_cue(query)
        multi_hop = self._is_multi_hop(query, clean, seeds, relational)

        if multi_hop:
            queries, used_llm = self._build_multi_hop_queries(
                query=query,
                clean_text=clean,
                seeds=seeds,
                llm=llm if use_llm_decomposition else None,
            )
            return RoutingResult(
                task_type=MULTI_HOP_DEBRIEFING,
                retrieval_mode=HYBRID_GRAPH,
                queries=queries,
                graph_seeds=seeds,
                reason="multiple_cues_or_relational_reasoning",
                used_llm_decomposition=used_llm,
            )

        return RoutingResult(
            task_type=SIMPLE_DEBRIEFING,
            retrieval_mode=HYBRID_TEXT,
            queries=[self._clip(query) or "nursing debriefing concept"],
            graph_seeds=seeds,
            reason="focused_concept_or_single_reasoning_error",
        )

    def _sanitize_exam_text(self, text: str) -> str:
        lines = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if OPTION_LINE.search(stripped):
                continue
            if re.search(r"(正确答案|答案[:：]|参考答案|解析[:：])", stripped):
                continue
            lines.append(stripped)
        return self._compact(" ".join(lines))

    def _compact(self, text: str) -> str:
        return re.sub(r"\s+", " ", text or "").strip()

    def _clip(self, text: str, n: int = 300) -> str:
        return self._compact(text)[:n]

    def _is_non_kb(self, query: str, stage: str) -> bool:
        if stage in DEBRIEF_STAGES or stage == "mcq_answer_only":
            return False
        if any(cue.lower() in query.lower() for cue in NON_KB_CUES):
            return not any(cue in query for cue in NURSING_CUES)
        return False

    def _has_relational_cue(self, query: str) -> bool:
        return any(cue in query for cue in RELATIONAL_CUES)

    def _link_entities(self, query: str, entity_linker) -> List[str]:
        if not entity_linker:
            return []
        try:
            return list(entity_linker(query))[:3]
        except Exception:
            return []

    def _is_multi_hop(self, query: str, clean_text: str, seeds: List[str], relational: bool) -> bool:
        cue_count = sum(1 for cue in RELATIONAL_CUES if cue in query)
        sentence_count = len([x for x in QUESTION_SPLIT.split(clean_text) if len(x.strip()) >= 8])
        long_case = len(clean_text) >= 220 or sentence_count >= 3
        explicit_multi = bool(
            re.search(r"综合|多项|多个|比较|区别|关系|关联|路径|机制|优先|从.*到|为什么.*如何", query)
        )
        graph_relational = bool(seeds and relational)
        dense_relational = cue_count >= 2 and len(query) >= 24
        return explicit_multi or long_case or dense_relational or graph_relational

    def _build_multi_hop_queries(self, query: str, clean_text: str, seeds: List[str], llm=None):
        if llm is not None:
            llm_queries = self._llm_subqueries(query, clean_text, llm)
            if llm_queries:
                return llm_queries, True

        queries = [self._clip(query)]
        for seed in seeds[:2]:
            queries.append(f"{seed} 风险因素 病因 机制")
            queries.append(f"{seed} 临床表现 护理评估 护理措施")

        for part in QUESTION_SPLIT.split(clean_text):
            part = self._clip(part, 180)
            if len(part) >= 12 and part not in queries:
                queries.append(part)
            if len(queries) >= self.max_subqueries:
                break

        return self._dedupe_queries(queries), False

    def _llm_subqueries(self, query: str, clean_text: str, llm) -> List[str]:
        prompt = f"""You are an intent-routing module for a nursing post-exam debriefing system.
Rewrite the input into up to {self.max_subqueries} short retrieval subqueries.
Rules:
1. Do not include answer option labels or answer keys.
2. Do not reproduce protected exam wording verbatim.
3. Focus on nursing concepts, clinical cues, reasoning pathway, risks, and care principles.
4. Return JSON only: {{"queries": ["...", "..."]}}

Input:
{self._clip(query + ' ' + clean_text, 1000)}
"""
        try:
            out = llm.infer([prompt])[0]
            match = re.search(r"\{.*\}", out, flags=re.S)
            data = json.loads(match.group(0) if match else out)
            queries = data.get("queries", [])
            return self._dedupe_queries([self._clip(q) for q in queries if isinstance(q, str)])
        except Exception:
            return []

    def _dedupe_queries(self, queries: List[str]) -> List[str]:
        out, seen = [], set()
        for query in queries:
            q = self._compact(query)
            if len(q) < 4 or q in seen:
                continue
            seen.add(q)
            out.append(q)
            if len(out) >= self.max_subqueries:
                break
        return out or ["nursing debriefing concept"]
