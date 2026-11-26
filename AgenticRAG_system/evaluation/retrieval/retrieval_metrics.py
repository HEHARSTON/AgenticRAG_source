"""Retrieval metrics for a caller-supplied ranking and relevance file.

No reference scores are stored here. Relevance grades and passage identifiers
come from the files supplied at runtime.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path


def unique_ranking(ranked_ids: list[str]) -> list[str]:
    seen = set()
    ordered = []
    for pid in ranked_ids:
        key = str(pid)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(key)
    return ordered


def dcg(grades: list[float], k: int) -> float:
    total = 0.0
    for index, grade in enumerate(grades[:k]):
        total += float(grade) / math.log2(index + 2)
    return total


def ndcg_at_k(ranked_ids: list[str], qrels: dict[str, float], k: int = 10) -> float:
    ranked_ids = unique_ranking(ranked_ids)
    gains = [float(qrels.get(pid, 0.0)) for pid in ranked_ids[:k]]
    ideal = sorted((grade for grade in qrels.values() if grade > 0), reverse=True)
    ideal_dcg = dcg(ideal, k)
    if ideal_dcg == 0:
        return 0.0
    return dcg(gains, k) / ideal_dcg


def recall_at_k(ranked_ids: list[str], qrels: dict[str, float], k: int = 10) -> float:
    ranked_ids = unique_ranking(ranked_ids)
    relevant = {pid for pid, grade in qrels.items() if grade > 0}
    if not relevant:
        return 0.0
    hit = relevant.intersection(ranked_ids[:k])
    return len(hit) / len(relevant)


def hit_at_k(ranked_ids: list[str], qrels: dict[str, float], k: int = 10) -> float:
    ranked_ids = unique_ranking(ranked_ids)
    relevant = {pid for pid, grade in qrels.items() if grade > 0}
    return 1.0 if relevant.intersection(ranked_ids[:k]) else 0.0


def mean_reciprocal_rank(ranked_ids: list[str], qrels: dict[str, float]) -> float:
    ranked_ids = unique_ranking(ranked_ids)
    relevant = {pid for pid, grade in qrels.items() if grade > 0}
    for index, pid in enumerate(ranked_ids, start=1):
        if pid in relevant:
            return 1.0 / index
    return 0.0


def load_qrels(path: Path) -> dict[str, dict[str, float]]:
    table: dict[str, dict[str, float]] = defaultdict(dict)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            qid = str(row["qid"])
            pid = str(row["passage_id"])
            grade = float(row.get("relevance") or 1)
            table[qid][pid] = grade
    return dict(table)


def load_query_types(path: Path) -> dict[str, str]:
    types: dict[str, str] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            types[str(row["qid"])] = str(row.get("query_type") or "")
    return types


def load_query_ids(path: Path) -> list[str]:
    ordered = []
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            qid = str(row["qid"])
            if qid and qid not in seen:
                seen.add(qid)
                ordered.append(qid)
    return ordered


def load_rankings(path: Path, system: str) -> dict[str, list[str]]:
    best: dict[str, dict[str, int]] = defaultdict(dict)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            qid = str(row["qid"])
            pid = str(row["passage_id"])
            rank = int(row["rank"])
            current = best[qid].get(pid)
            if current is None or rank < current:
                best[qid][pid] = rank
    return {
        qid: [pid for pid, _rank in sorted(ranks.items(), key=lambda item: (item[1], item[0]))]
        for qid, ranks in best.items()
    }


def score_run(
    system: str,
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, float]],
    query_types: dict[str, str],
    expected_qids: list[str],
    k: int = 10,
) -> list[dict]:
    """Score every listed query. A query with no ranked passages scores zero.

    Queries absent from the supplied relevance file are omitted. Ranked
    passages outside ``expected_qids`` are not added to the denominator.
    """
    rows = []
    for qid in expected_qids:
        qid = str(qid)
        rel = qrels.get(qid)
        if not rel:
            continue
        ranked = rankings.get(qid, [])
        rows.append({
            "system": system,
            "qid": qid,
            "query_type": query_types.get(qid, ""),
            "ndcg@10": ndcg_at_k(ranked, rel, k),
            "recall@10": recall_at_k(ranked, rel, k),
            "hit@10": hit_at_k(ranked, rel, k),
            "mrr": mean_reciprocal_rank(ranked, rel),
        })
    return rows


def _mean_row(system: str, query_type: str, items: list[dict]) -> dict:
    count = len(items)
    return {
        "system": system,
        "query_type": query_type,
        "n": count,
        "ndcg@10": sum(item["ndcg@10"] for item in items) / count,
        "recall@10": sum(item["recall@10"] for item in items) / count,
        "hit@10": sum(item["hit@10"] for item in items) / count,
        "mrr": sum(item["mrr"] for item in items) / count,
    }


def aggregate(rows: list[dict]) -> list[dict]:
    by_type: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_system: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_type[(row["system"], row["query_type"] or "unspecified")].append(row)
        by_system[row["system"]].append(row)
    summary = [_mean_row(system, "all", items) for system, items in sorted(by_system.items())]
    summary.extend(
        _mean_row(system, query_type, items)
        for (system, query_type), items in sorted(by_type.items())
    )
    return summary


def write_summary(out_dir: Path, per_query: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    query_path = out_dir / "per_query_metrics.csv"
    summary_path = out_dir / "summary_metrics.csv"
    query_fields = ["system", "qid", "query_type", "ndcg@10", "recall@10", "hit@10", "mrr"]
    summary_fields = ["system", "query_type", "n", "ndcg@10", "recall@10", "hit@10", "mrr"]
    with query_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=query_fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in query_fields} for row in per_query)
    with summary_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(aggregate(per_query))
