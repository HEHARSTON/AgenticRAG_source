from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intent_router import HYBRID_GRAPH, HYBRID_TEXT, IntentRouter  # noqa: E402


def test_focused_query_uses_text_retrieval() -> None:
    result = IntentRouter().route(
        text="护理风险评估原则",
        stage="post_interaction_explanation",
        use_llm_decomposition=False,
    )
    assert result.retrieval_mode == HYBRID_TEXT


def test_multi_cue_query_uses_graph_retrieval() -> None:
    result = IntentRouter().route(
        text="比较两种疾病的风险因素和护理措施",
        document="病例包含多个临床线索",
        stage="post_interaction_explanation",
        use_llm_decomposition=False,
    )
    assert result.retrieval_mode == HYBRID_GRAPH
