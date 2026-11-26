from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import main  # noqa: E402
from intent_router import HYBRID_GRAPH, RoutingResult  # noqa: E402


def test_answer_only_disables_anti_leakage_review() -> None:
    calls: list[str] = []
    originals = (
        main.build_debrief_route,
        main.debrief_retrieve,
        main.llm,
        main.anti_leakage_security.review_and_rewrite,
    )

    def route_stub(**kwargs):
        calls.append("route")
        assert kwargs["stage"] == "mcq_answer_only"
        return RoutingResult(
            task_type="multi_hop_debriefing",
            retrieval_mode=HYBRID_GRAPH,
            queries=["subquery"],
            graph_seeds=["seed"],
            reason="test",
        )

    def retrieve_stub(route):
        calls.append("retrieve")
        assert route.retrieval_mode == HYBRID_GRAPH
        return "evidence", ["source"]

    class GenerationStub:
        last_usage = {"total_tokens": 1, "prompt_tokens": 1, "completion_tokens": 0}

        def infer(self, prompts):
            calls.append("generate")
            assert "evidence" in prompts[0]
            return ["A"]

    def review_stub(*args, **kwargs):
        calls.append("security_review")
        raise AssertionError("anti-leakage review must stay disabled for NNLE answering")

    try:
        main.build_debrief_route = route_stub
        main.debrief_retrieve = retrieve_stub
        main.llm = GenerationStub()
        main.anti_leakage_security.review_and_rewrite = review_stub
        label, sources, route_info, usage, generation_label = main.run_answer_only_mcq("sample")
    finally:
        (
            main.build_debrief_route,
            main.debrief_retrieve,
            main.llm,
            main.anti_leakage_security.review_and_rewrite,
        ) = originals

    assert calls == ["route", "retrieve", "generate"]
    assert label == generation_label == "A"
    assert sources == ["source"]
    assert route_info["retrieval_mode"] == HYBRID_GRAPH
    assert route_info["security_reviews"] == []
    assert route_info["anti_leakage_security"] == "disabled"
    assert usage["total_tokens"] == 1


def test_unparseable_answer_is_scored_blank() -> None:
    assert main._valid_option_label("The answer is A") == ""
    assert main._valid_option_label("a") == "A"
