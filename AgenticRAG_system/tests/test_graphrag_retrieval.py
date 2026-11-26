from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from graphrag_retriever import GraphRAG  # noqa: E402


def _graph():
    retriever = object.__new__(GraphRAG)
    retriever.typ = {
        "肺炎": "疾病",
        "发热": "症状体征",
        "长期卧床": "病因危险因素",
    }
    retriever.out = {
        "长期卧床": [("风险因素", "肺炎")],
        "肺炎": [("表现为", "发热")],
    }
    retriever.incoming = {
        "肺炎": [("风险因素", "长期卧床")],
        "发热": [("表现为", "肺炎")],
    }
    retriever.names = ["长期卧床", "肺炎", "发热"]
    retriever.faiss = None
    retriever.data = [
        "长期卧床增加肺炎发生风险。",
        "肺炎表现为发热。",
        "发热时需要评估呼吸和循环。",
    ]
    retriever.content2id = {text: index for index, text in enumerate(retriever.data)}
    retriever.prov = {"长期卧床": [0], "肺炎": [1], "发热": [2]}
    return retriever


def test_relational_query_expands_two_hops_when_links_exist() -> None:
    passages = _graph().retrieve("长期卧床为什么会增加风险", k=10)
    texts = [text for _pid, text in passages]
    assert texts[0].startswith("长期卧床")
    assert any("发热时需要评估" in text for text in texts)


def test_query_without_seed_returns_no_graph_passages() -> None:
    assert _graph().retrieve("今天天气如何", k=10) == []
