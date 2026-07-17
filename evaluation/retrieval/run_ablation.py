# -*- coding: utf-8 -*-
"""Run the Figure 3 retrieval-component ablation on 300 evaluation queries.

Configurations:
1. Full Agentic-RAG.
2. -Rerank: preserve intent routing and routed evidence sources, but remove
   the reranker and retain RRF ordering.
3. -Intent routing: retrieve hybrid text and graph evidence for every query.
4. -Graph retrieval: remove graph evidence and retain hybrid text evidence.
5. -Hybrid text retrieval: remove BM25 and dense-vector evidence; queries
   routed to graph retrieval retain graph evidence.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import openpyxl

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from bm25_retriever import BM25
from faiss_retriever import FaissRetriever
from graphrag_retriever import GraphRAG
from intent_router import HYBRID_GRAPH, IntentRouter
from rerank_model import reRankLLM


def repo_path_from_env(name: str, default: str) -> Path:
    path = Path(os.environ.get(name, default))
    return path if path.is_absolute() else REPO_ROOT / path


GRAPH = repo_path_from_env("NEKG_GRAPH_PATH", "private_data/NEKG/graph_full.json")
PROVENANCE = repo_path_from_env(
    "NEKG_PROVENANCE_PATH",
    "private_data/NEKG/node_provenance.json",
)
XLSX = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "private_data" / "retrieval_ablation_300.xlsx"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else SCRIPT_DIR / "runs_ablation_300"
QCSV = Path(sys.argv[3]) if len(sys.argv) > 3 else OUT / "retrieval_ablation_300_queries.csv"

K = int(os.environ.get("RETRIEVAL_TOP_K", "10"))
RRF_TEXT_CANDIDATES = int(os.environ.get("RRF_TEXT_CANDIDATES", str(K * 2)))
GRAPH_CAND = int(os.environ.get("GRAPH_CANDIDATES", str(K)))
RRF_K = int(os.environ.get("RRF_K", "60"))
OUT.mkdir(parents=True, exist_ok=True)
QCSV.parent.mkdir(parents=True, exist_ok=True)


class Doc:
    def __init__(self, text: str, pid: int, source: str = ""):
        self.page_content = text
        self.metadata = {"id": pid, "source": source}


data_path = REPO_ROOT / "data_splits.json"
if not GRAPH.exists():
    raise FileNotFoundError("未找到本地NEKG图谱文件，请通过私有运行环境提供graph_full.json。")
with data_path.open(encoding="utf-8") as f:
    data = json.load(f)
content2id = {line.strip(): i for i, line in enumerate(data)}
faiss = FaissRetriever(str(REPO_ROOT / "pre_train_model" / "m3e-large"), data)
bm25 = BM25(data)
rerank = reRankLLM(str(REPO_ROOT / "pre_train_model" / "bge-reranker-large"))
gr = GraphRAG(str(GRAPH), faiss, data, provenance_path=str(PROVENANCE))
intent_router = IntentRouter()
print("graph:", GRAPH)
print(
    "retrieval configuration:",
    {
        "top_k": K,
        "text_candidates_per_retriever": K,
        "rrf_text_candidates": RRF_TEXT_CANDIDATES,
        "graph_candidates": GRAPH_CAND,
        "rrf_k": RRF_K,
    },
)


def pid_of(doc):
    pid = (doc.metadata or {}).get("id")
    return pid if pid is not None else content2id.get(doc.page_content.strip(), -1)


def tag_docs(docs, source: str):
    for doc in docs:
        doc.metadata = dict(doc.metadata or {})
        doc.metadata["source"] = source
    return docs


def dedup(docs):
    pool, seen = [], set()
    for doc in docs:
        pid = pid_of(doc)
        if pid is not None and pid >= 0 and pid not in seen:
            seen.add(pid)
            pool.append(doc)
    return pool


def rrf_doc_lists(lists, c: int = RRF_K, limit: int | None = None):
    scores = {}
    id_to_doc = {}
    for docs in lists:
        for rank, doc in enumerate(docs, 1):
            pid = pid_of(doc)
            if pid is None or pid < 0:
                continue
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (c + rank)
            id_to_doc.setdefault(pid, doc)
    ranked = [id_to_doc[pid] for pid, _ in sorted(scores.items(), key=lambda item: -item[1])]
    return ranked if limit is None else ranked[:limit]


def dense_docs_for(query: str):
    pairs = faiss.GetTopK(query, K)
    return tag_docs([doc for doc, _ in pairs], "text")


def graph_docs_for(query: str):
    if not gr.link(query):
        return []
    return [
        Doc(text, pid, "graph")
        for pid, text in gr.retrieve(query, GRAPH_CAND)
        if 0 <= pid < len(data)
    ]


def hybrid_text_docs(bm_docs, dense_docs):
    return rrf_doc_lists(
        [tag_docs(bm_docs, "text"), dense_docs],
        limit=RRF_TEXT_CANDIDATES,
    )


def rerank_docs(query: str, docs):
    docs = dedup(docs)
    if not docs:
        return []
    return rerank.predict(query, docs)[:K]


def route_for(row: dict) -> str:
    decision = intent_router.route(
        text=str(row.get("query") or ""),
        stage="post_interaction_explanation",
        entity_linker=gr.link,
        use_llm_decomposition=False,
    )
    return "graph_multihop" if decision.retrieval_mode == HYBRID_GRAPH else "ordinary_knowledge"


def read_queries(path: Path):
    workbook = openpyxl.load_workbook(path, read_only=True)
    worksheet = workbook[workbook.sheetnames[0]]
    rows = list(worksheet.iter_rows(values_only=True))
    header = {column: i for i, column in enumerate(rows[0])}
    queries = []
    for row in rows[1:]:
        if not row[header["qid"]]:
            continue
        queries.append({key: row[i] if i < len(row) else "" for key, i in header.items()})
    return queries


queries = read_queries(XLSX)
print("queries:", len(queries))
with QCSV.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["qid", "query", "route", "query_type"])
    for row in queries:
        writer.writerow([row["qid"], row["query"], route_for(row), row.get("query_type", "")])

systems = [
    "full_agentic_rag",
    "minus_rerank",
    "minus_intent_routing",
    "minus_graph_retrieval",
    "minus_hybrid_text_retrieval",
]
writers, files = {}, {}
for system in systems:
    file = (OUT / f"run_{system}.csv").open("w", encoding="utf-8-sig", newline="")
    files[system] = file
    writer = csv.writer(file)
    writer.writerow(["qid", "rank", "passage_id", "passage_text"])
    writers[system] = writer


def emit(system: str, qid, docs):
    for rank, doc in enumerate(docs[:K], 1):
        writers[system].writerow([qid, rank, pid_of(doc), doc.page_content.strip()])


t0 = time.time()
for n, row in enumerate(queries, 1):
    qid = row["qid"]
    query = str(row["query"])
    route = route_for(row)

    bm_docs = bm25.GetBM25TopK(query, K)
    dense_docs = dense_docs_for(query)
    graph_docs = graph_docs_for(query)
    text_docs = hybrid_text_docs(bm_docs, dense_docs)

    routed_docs = text_docs + graph_docs if route == "graph_multihop" else text_docs
    emit("full_agentic_rag", qid, rerank_docs(query, routed_docs))

    no_rerank_docs = (
        rrf_doc_lists([text_docs, graph_docs]) if route == "graph_multihop" else text_docs
    )
    emit("minus_rerank", qid, no_rerank_docs)

    emit("minus_intent_routing", qid, rerank_docs(query, text_docs + graph_docs))
    emit("minus_graph_retrieval", qid, rerank_docs(query, text_docs))
    graph_only_docs = graph_docs if route == "graph_multihop" else []
    emit("minus_hybrid_text_retrieval", qid, rerank_docs(query, graph_only_docs))

    if n % 25 == 0:
        print(f"  {n}/{len(queries)} ({time.time() - t0:.0f}s)")

for file in files.values():
    file.close()

print(f"done -> {OUT}/run_*.csv ({time.time() - t0:.0f}s)")
