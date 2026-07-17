from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import main  # noqa: E402
from intent_router import HYBRID_GRAPH, RoutingResult  # noqa: E402


def test_answer_only_uses_route_retrieve_generate_and_review() -> None:
    calls: list[str] = []
    originals = (
        main.build_debrief_route,
        main.debrief_retrieve,
        main.generate_answer_with_review,
    )

    def fake_route(**kwargs):
        calls.append("route")
        assert kwargs["stage"] == "mcq_answer_only"
        return RoutingResult(
            task_type="multi_hop_debriefing",
            retrieval_mode=HYBRID_GRAPH,
            queries=["subquery"],
            graph_seeds=["seed"],
            reason="test",
        )

    def fake_retrieve(route):
        calls.append("retrieve")
        assert route.retrieval_mode == HYBRID_GRAPH
        return "evidence", ["source"]

    def fake_generate_and_review(prompt, exam_content="", evidence=""):
        calls.append("generate_and_safety_review")
        assert evidence == "evidence"
        return "A", {"safe": True}, {"total_tokens": 1}, "A"

    try:
        main.build_debrief_route = fake_route
        main.debrief_retrieve = fake_retrieve
        main.generate_answer_with_review = fake_generate_and_review
        label, sources, route_info, usage, generation_label = main.run_answer_only_mcq("sample")
    finally:
        (
            main.build_debrief_route,
            main.debrief_retrieve,
            main.generate_answer_with_review,
        ) = originals

    assert calls == ["route", "retrieve", "generate_and_safety_review"]
    assert label == generation_label == "A"
    assert sources == ["source"]
    assert route_info["retrieval_mode"] == HYBRID_GRAPH
    assert route_info["security_reviews"] == [{"safe": True}]
    assert usage["total_tokens"] == 1
