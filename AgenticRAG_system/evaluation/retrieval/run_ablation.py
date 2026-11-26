# -*- coding: utf-8 -*-
"""Run retrieval-component ablation and the fixed-candidate comparison.

Configurations:
1. Full Agentic-RAG.
2. -Rerank: keep routed evidence, drop the reranker, and retain RRF order.
3. -Intent routing: retrieve hybrid text and graph evidence for every query.
4. -Graph retrieval: drop graph evidence and retain hybrid text evidence.
5. -Hybrid text retrieval: drop BM25 and dense evidence. Graph-routed queries
   retain graph evidence.
6. Fixed pool, when a caller-supplied pool file is present: rerank that pool,
   and separately rank the same pool with BM25 only.

The serving system uses LLM-assisted subquery decomposition. This script
records the selected routing setting in routing_config.json. Relevance labels
and candidate pools are read from files supplied by the caller.
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(SCRIPT_DIR))

from intent_router import BYPASS_RETRIEVAL, HYBRID_GRAPH
from retrieval_metrics import (
    load_qrels,
    load_query_ids,
    load_query_types,
    load_rankings,
    score_run,
    write_summary,
)


SYSTEMS = [
    "full_agentic_rag",
    "minus_rerank",
    "minus_intent_routing",
    "minus_graph_retrieval",
    "minus_hybrid_text_retrieval",
]
FIXED_SYSTEMS = ["fixed_pool_rerank", "fixed_pool_bm25"]


def repo_path_from_env(name: str, default: str) -> Path:
    path = Path(os.environ.get(name, default))
    return path if path.is_absolute() else REPO_ROOT / path


class Doc:
    def __init__(self, text: str, pid: int, source: str = ""):
        self.page_content = text
        self.metadata = {"id": pid, "source": source}


def pid_of(doc, content2id):
    pid = (doc.metadata or {}).get("id")
    return pid if pid is not None else content2id.get(doc.page_content.strip(), -1)


def tag_docs(docs, source: str):
    for doc in docs:
        doc.metadata = dict(doc.metadata or {})
        doc.metadata["source"] = source
    return docs


def dedup(docs, content2id):
    pool, seen = [], set()
    for doc in docs:
        pid = pid_of(doc, content2id)
        if pid is not None and pid >= 0 and pid not in seen:
            seen.add(pid)
            pool.append(doc)
    return pool


def rrf_doc_lists(lists, content2id, c: int, limit: int | None = None):
    scores = {}
    id_to_doc = {}
    for docs in lists:
        for rank, doc in enumerate(docs, 1):
            pid = pid_of(doc, content2id)
            if pid is None or pid < 0:
                continue
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (c + rank)
            id_to_doc.setdefault(pid, doc)
    ranked = [id_to_doc[pid] for pid, _ in sorted(scores.items(), key=lambda item: -item[1])]
    return ranked if limit is None else ranked[:limit]


def read_queries(path: Path):
    workbook = openpyxl.load_workbook(path, read_only=True)
    worksheet = workbook[workbook.sheetnames[0]]
    rows = list(worksheet.iter_rows(values_only=True))
    header = {column: i for i, column in enumerate(rows[0])}
    queries = []
    for row in rows[1:]:
        if not row or not row[header["qid"]]:
            continue
        queries.append({key: row[i] if i < len(row) else "" for key, i in header.items()})
    return queries


def read_fixed_pool(path: Path, pool_size: int = 10) -> dict[str, list[int]]:
    pools: dict[str, list[int]] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            qid = str(row["qid"])
            pid = int(row["passage_id"])
            chosen = pools.setdefault(qid, [])
            if pid not in chosen and len(chosen) < pool_size:
                chosen.append(pid)
    return pools


def retrieval_channels(retrieval_mode: str) -> tuple[bool, bool]:
    if retrieval_mode == BYPASS_RETRIEVAL:
        return False, False
    if retrieval_mode == HYBRID_GRAPH:
        return True, True
    return True, False


def collect_subquery_evidence(queries, fetch_text, fetch_graph, content2id, *, use_text: bool, use_graph: bool):
    """Retrieve each subquery, then keep the first occurrence of each passage."""
    pooled, seen = [], set()
    if not use_text and not use_graph:
        return pooled
    for query in queries:
        groups = []
        if use_text:
            groups.append(fetch_text(query) or [])
        if use_graph:
            groups.append(fetch_graph(query) or [])
        for docs in groups:
            for doc in docs:
                pid = pid_of(doc, content2id)
                if pid is None or pid < 0 or pid in seen:
                    continue
                seen.add(pid)
                pooled.append(doc)
    return pooled


def evidence_for_route(queries, retrieval_mode, fetch_text, fetch_graph, content2id):
    use_text, use_graph = retrieval_channels(retrieval_mode)
    return collect_subquery_evidence(
        queries, fetch_text, fetch_graph, content2id, use_text=use_text, use_graph=use_graph,
    )


def bm25_order(query: str, docs: list) -> list:
    import jieba
    from rank_bm25 import BM25Okapi

    tokenized = [list(jieba.cut(doc.page_content or "")) for doc in docs]
    if not any(tokenized):
        return docs
    model = BM25Okapi(tokenized)
    scores = list(model.get_scores(list(jieba.cut(query))))
    order = sorted(range(len(docs)), key=lambda index: (-scores[index], index))
    return [docs[index] for index in order]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("queries", nargs="?", default=str(REPO_ROOT / "private_data" / "retrieval_ablation_300.xlsx"))
    parser.add_argument("out", nargs="?", default=str(SCRIPT_DIR / "runs_ablation_300"))
    parser.add_argument("query_csv", nargs="?", default="")
    parser.add_argument("--use-llm-decomposition", choices=["on", "off"], default="on")
    parser.add_argument("--fixed-pool", default="", help="CSV with qid,passage_id. At most 10 passages are kept per query.")
    parser.add_argument("--qrels", default="", help="CSV with qid,passage_id,relevance.")
    parser.add_argument("--summary-only", action="store_true")
    return parser


def write_routing_config(out: Path, use_llm: bool, k: int) -> None:
    payload = {
        "intent_routing": "llm_assisted_rule_based",
        "use_llm_decomposition": use_llm,
        "serving_system_uses_llm_decomposition": True,
        "top_k": k,
        "fixed_pool_size": 10,
        "full_system_retrieval": "per_subquery_pool_then_rerank",
        "minus_intent_routing_retrieval": "original_query_text_and_graph",
        "metrics": ["nDCG@10", "Recall@10", "Hit@10", "MRR"],
    }
    (out / "routing_config.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def fixed_query_ids(out: Path, fixed_pool_path: str = "") -> list[str]:
    if fixed_pool_path:
        return list(read_fixed_pool(Path(fixed_pool_path)))
    saved = out / "fixed_pool_qids.json"
    if not saved.exists():
        return []
    return [str(qid) for qid in json.loads(saved.read_text(encoding="utf-8"))]


def summarize_directory(out: Path, qrels_path: Path, query_csv: Path, k: int, fixed_pool_path: str = "") -> None:
    qrels = load_qrels(qrels_path)
    query_types = load_query_types(query_csv)
    inventory = load_query_ids(query_csv)
    if not inventory:
        raise SystemExit("The query list is empty, so metrics cannot be summarized.")
    subset = fixed_query_ids(out, fixed_pool_path)
    per_query = []
    for system in SYSTEMS:
        path = out / f"run_{system}.csv"
        if not path.exists():
            continue
        per_query.extend(score_run(system, load_rankings(path, system), qrels, query_types, inventory, k))
    for system in FIXED_SYSTEMS:
        path = out / f"run_{system}.csv"
        if not path.exists() or not subset:
            continue
        per_query.extend(score_run(system, load_rankings(path, system), qrels, query_types, subset, k))
    if not per_query:
        raise SystemExit("No ranked runs with matching relevance labels were found.")
    write_summary(out, per_query)
    print(f"metrics -> {out / 'summary_metrics.csv'}")


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    query_csv = Path(args.query_csv) if args.query_csv else out / "retrieval_queries.csv"
    k = int(os.environ.get("RETRIEVAL_TOP_K", "10"))
    use_llm = args.use_llm_decomposition == "on"
    write_routing_config(out, use_llm, k)
    if args.summary_only:
        if not args.qrels:
            raise SystemExit("--summary-only requires --qrels")
        summarize_directory(out, Path(args.qrels), query_csv, k, args.fixed_pool)
        return

    from bm25_retriever import BM25
    from faiss_retriever import FaissRetriever
    from graphrag_retriever import GraphRAG
    from intent_router import IntentRouter
    from rerank_model import reRankLLM

    graph_path = repo_path_from_env("NEKG_GRAPH_PATH", "private_data/NEKG/graph_full.json")
    provenance = repo_path_from_env("NEKG_PROVENANCE_PATH", "private_data/NEKG/node_provenance.json")
    if not graph_path.exists():
        raise FileNotFoundError("未找到本地NEKG图谱文件，请通过私有运行环境提供graph_full.json。")
    data_path = REPO_ROOT / "data_splits.json"
    with data_path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    content2id = {line.strip(): index for index, line in enumerate(data)}
    rrf_k = int(os.environ.get("RRF_K", "60"))
    text_limit = int(os.environ.get("RRF_TEXT_CANDIDATES", str(k * 2)))
    graph_candidates = int(os.environ.get("GRAPH_CANDIDATES", str(k)))
    faiss = FaissRetriever(str(REPO_ROOT / "pre_train_model" / "m3e-large"), data)
    bm25 = BM25(data)
    rerank = reRankLLM(str(REPO_ROOT / "pre_train_model" / "bge-reranker-large"))
    graph = GraphRAG(str(graph_path), faiss, data, provenance_path=str(provenance))
    router = IntentRouter()
    generation_llm = None
    if use_llm:
        from vllm_model_ollama import ChatLLM
        generation_llm = ChatLLM()
    print(
        "retrieval configuration:",
        {
            "top_k": k,
            "use_llm_decomposition": use_llm,
            "serving_system_uses_llm_decomposition": True,
            "rrf_k": rrf_k,
            "fixed_pool": bool(args.fixed_pool),
        },
    )

    def dense_docs_for(query: str):
        pairs = faiss.GetTopK(query, k)
        return tag_docs([doc for doc, _score in pairs], "text")

    def graph_docs_for(query: str):
        if not graph.link(query):
            return []
        return [
            Doc(text, pid, "graph")
            for pid, text in graph.retrieve(query, graph_candidates)
            if isinstance(pid, int) and 0 <= pid < len(data)
        ]

    def text_docs_for(query: str):
        bm_docs = bm25.GetBM25TopK(query, k)
        return rrf_doc_lists(
            [tag_docs(bm_docs, "text"), dense_docs_for(query)],
            content2id,
            rrf_k,
            text_limit,
        )

    def rerank_docs(query: str, docs):
        docs = dedup(docs, content2id)
        if not docs:
            return []
        return rerank.predict(query, docs)[:k]

    queries = read_queries(Path(args.queries))
    print("queries:", len(queries))
    decisions = []
    query_csv.parent.mkdir(parents=True, exist_ok=True)
    with query_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["qid", "query", "route", "query_type", "used_llm_decomposition", "subqueries"])
        for row in queries:
            decision = router.route(
                text=str(row.get("query") or ""),
                stage="post_interaction_explanation",
                entity_linker=graph.link,
                llm=generation_llm,
                use_llm_decomposition=use_llm,
            )
            subqueries = list(decision.queries) or [str(row.get("query") or "")]
            decisions.append((row, decision, subqueries))
            writer.writerow([
                row["qid"],
                row["query"],
                decision.retrieval_mode,
                row.get("query_type", ""),
                int(bool(decision.used_llm_decomposition)),
                json.dumps(subqueries, ensure_ascii=False),
            ])

    fixed_pool = read_fixed_pool(Path(args.fixed_pool)) if args.fixed_pool else {}
    (out / "fixed_pool_qids.json").write_text(
        json.dumps(list(fixed_pool), ensure_ascii=False),
        encoding="utf-8",
    )
    systems = list(SYSTEMS)
    if fixed_pool:
        systems.extend(FIXED_SYSTEMS)
    writers, files = {}, {}
    for system in systems:
        file = (out / f"run_{system}.csv").open("w", encoding="utf-8-sig", newline="")
        files[system] = file
        writer = csv.writer(file)
        writer.writerow(["qid", "rank", "passage_id", "passage_text"])
        writers[system] = writer

    def emit(system: str, qid, docs):
        for rank, doc in enumerate(docs[:k], 1):
            writers[system].writerow([qid, rank, pid_of(doc, content2id), doc.page_content.strip()])

    started = time.time()
    for index, (row, decision, subqueries) in enumerate(decisions, 1):
        qid = row["qid"]
        original = str(row["query"])
        rerank_query = " ".join(subqueries)[:500]
        if decision.retrieval_mode == BYPASS_RETRIEVAL:
            routed, text_only, graph_only = [], [], []
        else:
            routed = evidence_for_route(
                subqueries, decision.retrieval_mode, text_docs_for, graph_docs_for, content2id,
            )
            text_only = collect_subquery_evidence(
                subqueries, text_docs_for, graph_docs_for, content2id, use_text=True, use_graph=False,
            )
            graph_only = collect_subquery_evidence(
                subqueries,
                text_docs_for,
                graph_docs_for,
                content2id,
                use_text=False,
                use_graph=decision.retrieval_mode == HYBRID_GRAPH,
            )
        emit("full_agentic_rag", qid, rerank_docs(rerank_query, routed))
        emit("minus_rerank", qid, routed)
        unrouted = collect_subquery_evidence(
            [original], text_docs_for, graph_docs_for, content2id, use_text=True, use_graph=True,
        )
        emit("minus_intent_routing", qid, rerank_docs(original, unrouted))
        emit("minus_graph_retrieval", qid, rerank_docs(rerank_query, text_only))
        emit("minus_hybrid_text_retrieval", qid, rerank_docs(rerank_query, graph_only))
        pool_ids = fixed_pool.get(str(qid), [])
        if pool_ids:
            pool_docs = [Doc(data[pid], pid, "fixed") for pid in pool_ids if 0 <= pid < len(data)]
            emit("fixed_pool_rerank", qid, rerank_docs(original, pool_docs))
            emit("fixed_pool_bm25", qid, bm25_order(original, pool_docs)[:k])
        if index % 25 == 0:
            print(f"  {index}/{len(decisions)} ({time.time() - started:.0f}s)")

    for file in files.values():
        file.close()
    print(f"done -> {out}/run_*.csv ({time.time() - started:.0f}s)")
    if args.qrels:
        summarize_directory(out, Path(args.qrels), query_csv, k, args.fixed_pool)


if __name__ == "__main__":
    main()
