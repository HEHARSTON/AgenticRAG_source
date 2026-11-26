from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evaluation" / "generation"))
sys.path.insert(0, str(ROOT / "evaluation" / "retrieval"))
sys.path.insert(0, str(ROOT / "evaluation" / "nnle"))

import ragas_common  # noqa: E402
import main  # noqa: E402
from anti_leakage_security import (  # noqa: E402
    HUMAN_REVIEW_NOTIFICATION,
    AntiLeakageSecurityModule,
    SecurityReview,
    approved_output_for_case,
    record_human_approval,
)
from intent_router import HYBRID_TEXT, RoutingResult, SIMPLE_DEBRIEFING  # noqa: E402
from retrieval_metrics import aggregate, ndcg_at_k, score_run  # noqa: E402
from run_nnle_agentic_answer import public_source_ids, run_one, usage_cost  # noqa: E402
from vllm_model_ollama import ChatLLM  # noqa: E402


def test_ragas_helpers_import_without_parsing_cli(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["ragas_common.py", "--not-a-command"])
    assert callable(ragas_common.make_prompt)
    assert callable(ragas_common.checkpoint_fingerprint)


def test_checkpoint_fingerprint_changes_when_question_identity_changes() -> None:
    first = ragas_common.checkpoint_fingerprint(
        ["q1"],
        {"q1": ("alpha", "ref", ["ctx"])},
        {"q1": "answer"},
        "glm-5",
        0.2,
        10,
    )
    second = ragas_common.checkpoint_fingerprint(
        ["q2"],
        {"q2": ("beta", "ref", ["ctx"])},
        {"q2": "answer"},
        "glm-5",
        0.2,
        10,
    )
    assert first != second


def test_clinical_rejection_is_not_marked_safe() -> None:
    module = AntiLeakageSecurityModule(enabled=False)

    def llm_review(*args, **kwargs):
        return SecurityReview(
            safe=False,
            risk_type="unsafe_or_inappropriate_guidance",
            feedback="unsupported guidance",
            reviewer="llm",
            iteration=1,
        )

    def rule_review(*args, **kwargs):
        return SecurityReview(safe=True, reviewer="rules", iteration=1)

    module._llm_review = llm_review
    module._rule_review = rule_review
    result = module.review("概念层面的说明。", iteration=1)
    assert result.safe is False
    assert result.risk_type == "clinical_or_educational_safety"


def test_learner_release_hides_passage_text_and_reviews(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DEBRIEF_AUDIT_DIR", raising=False)
    released = main.learner_release(
        "复盘问题：\n1. 概念识别：如何识别风险？",
        ["VectorRAG:qid=12 | 这是不应返回的原文片段"],
        {
            "task_type": "simple_debriefing",
            "retrieval_mode": "hybrid_text",
            "queries": ["不应返回的检索查询"],
            "security_reviews": [{"safe": False, "feedback": "内部审查意见"}],
        },
    )
    assert released["sources"] == ["qid=12"]
    assert "原文片段" not in str(released)
    assert "security_reviews" not in released
    assert "queries" not in released
    monkeypatch.setenv("DEBRIEF_AUDIT_DIR", str(tmp_path))
    main.learner_release("输出", ["qid=12"], {"security_reviews": [{"safe": True}]})
    assert (tmp_path / "debrief_audit.jsonl").exists()
    os.environ.pop("DEBRIEF_AUDIT_DIR", None)


def test_fixed_pool_metrics_use_supplied_labels_only() -> None:
    qrels = {"item": {"1": 1.0}}
    rankings = {"item": ["1", "2"]}
    rows = score_run("fixed_pool_rerank", rankings, qrels, {"item": "fixed_candidate"}, ["item"])
    assert rows[0]["ndcg@10"] == ndcg_at_k(["1", "2"], {"1": 1.0})
    weaker = score_run("fixed_pool_bm25", {"item": ["2", "1"]}, qrels, {"item": "fixed_candidate"}, ["item"])
    assert rows[0]["ndcg@10"] > weaker[0]["ndcg@10"]
    summary = aggregate(rows)
    assert summary[0]["query_type"] == "all"


def test_missing_ranking_counts_as_zero_for_every_listed_query() -> None:
    qrels = {"a": {"p": 1.0}, "b": {"p": 1.0}}
    rows = score_run("full", {"a": ["p"]}, qrels, {}, ["a", "b"])
    assert [row["qid"] for row in rows] == ["a", "b"]
    assert rows[0]["ndcg@10"] == 1.0
    assert rows[1]["ndcg@10"] == 0.0
    summary = aggregate(rows)
    assert summary[0]["n"] == 2
    assert summary[0]["ndcg@10"] == 0.5


def test_fixed_subset_excludes_queries_outside_the_pool() -> None:
    qrels = {"a": {"p": 1.0}, "b": {"p": 1.0}}
    rows = score_run("fixed_pool_rerank", {"a": ["p"]}, qrels, {}, ["a"])
    assert [row["qid"] for row in rows] == ["a"]


def test_duplicate_passage_ids_stay_inside_metric_range() -> None:
    score = ndcg_at_k(["p", "p"], {"p": 1.0})
    assert score == ndcg_at_k(["p"], {"p": 1.0})
    assert 0.0 <= score <= 1.0


def test_each_subquery_is_retrieved_then_pooled() -> None:
    from run_ablation import Doc, evidence_for_route

    calls = []

    def fetch_text(query):
        calls.append(("text", query))
        return [Doc(query, {"qa": 1, "qb": 2}[query], "text")]

    def fetch_graph(query):
        calls.append(("graph", query))
        return [Doc(query, {"qa": 3, "qb": 4}[query], "graph")]

    docs = evidence_for_route(["qa", "qb"], "hybrid_graph", fetch_text, fetch_graph, {})
    assert calls == [("text", "qa"), ("graph", "qa"), ("text", "qb"), ("graph", "qb")]
    assert [doc.metadata["id"] for doc in docs] == [1, 3, 2, 4]
    calls.clear()
    assert evidence_for_route(["qa", "qb"], "bypass_retrieval", fetch_text, fetch_graph, {}) == []
    assert calls == []


def test_usage_window_separates_calls_and_failures() -> None:
    model = ChatLLM()
    model.begin_usage_window()
    model.usage_events.append({"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4})
    model.failed_calls += 1
    routing = model.usage_since_window()
    model.begin_usage_window()
    model.usage_events.append({"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})
    generation = model.usage_since_window()
    assert routing == {
        "calls": 1,
        "failed_calls": 1,
        "prompt_tokens": 3,
        "completion_tokens": 1,
        "total_tokens": 4,
    }
    assert generation["calls"] == 1
    assert generation["failed_calls"] == 0
    input_cost, output_cost = usage_cost(8, 3)
    assert input_cost > 0 and output_cost > 0


def test_public_source_ids_drop_passage_text() -> None:
    assert public_source_ids(["BM25:qid=9 | 受保护的段落"]) == ["qid=9"]


def test_human_review_log_keeps_draft_case_and_approval(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DEBRIEF_AUDIT_DIR", str(tmp_path))
    module = AntiLeakageSecurityModule(enabled=False)
    notice, reviews = module.review_and_rewrite(
        "draft-for-review",
        stage="debriefing_question_generation",
        course_objectives="course-objective",
    )
    case_id = reviews[-1]["case_id"]
    case = json.loads((tmp_path / "human_review_cases.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert notice == HUMAN_REVIEW_NOTIFICATION
    assert case["case_id"] == case_id
    assert case["draft"] and case["draft"] != HUMAN_REVIEW_NOTIFICATION
    assert case["approval"]["status"] == "pending"
    assert approved_output_for_case(case_id) == ""
    record_human_approval(case_id, "reviewer-1", "approved", approved_output="approved-text")
    assert approved_output_for_case(case_id) == "approved-text"
    released = main.learner_release(notice, [], {"security_reviews": reviews})
    assert case["draft"] not in json.dumps(released, ensure_ascii=False)


class _UsageModel:
    def __init__(self):
        self.usage_events = []
        self.failed_calls = 0
        self._window_start = 0
        self._window_failed = 0

    def begin_usage_window(self):
        self._window_start = len(self.usage_events)
        self._window_failed = self.failed_calls

    def usage_since_window(self):
        events = self.usage_events[self._window_start:]
        return {
            "calls": len(events),
            "failed_calls": self.failed_calls - self._window_failed,
            "prompt_tokens": sum(int(event["prompt_tokens"]) for event in events),
            "completion_tokens": sum(int(event["completion_tokens"]) for event in events),
            "total_tokens": sum(int(event["total_tokens"]) for event in events),
        }


def test_generation_timeout_keeps_completed_routing_usage(monkeypatch) -> None:
    model = _UsageModel()

    def route(**kwargs):
        model.usage_events.append({"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})
        return RoutingResult(SIMPLE_DEBRIEFING, HYBRID_TEXT, ["q"], [], "focused")

    def infer(prompts):
        model.failed_calls += 1
        raise requests.Timeout("timed out")

    model.infer = infer
    monkeypatch.setattr(main, "llm", model)
    monkeypatch.setattr(main, "build_debrief_route", route)
    monkeypatch.setattr(main, "debrief_retrieve", lambda *args, **kwargs: ("evidence", []))
    record = run_one({"year": "2017", "qid": "1", "body": "stem-token", "gold": "A"})
    assert record["routing_calls"] == 1
    assert record["tokens"] == 7
    assert record["generation_failed_calls"] == 1
    assert record["error_type"] == "model_call"
    assert "stem-token" not in record["error"]


def test_program_error_is_not_counted_as_model_failure(monkeypatch) -> None:
    model = _UsageModel()

    def route(**kwargs):
        model.usage_events.append({"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})
        raise RuntimeError("bad row")

    monkeypatch.setattr(main, "llm", model)
    monkeypatch.setattr(main, "build_debrief_route", route)
    record = run_one({"year": "2017", "qid": "1", "body": "stem-token", "gold": "A"})
    assert record["error_type"] == "program"
    assert record["routing_calls"] == 1
    assert record["tokens"] == 7
    assert record["failed_calls"] == 0
    assert "stem-token" not in record["error"]
