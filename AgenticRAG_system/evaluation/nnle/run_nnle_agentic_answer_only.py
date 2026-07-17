# -*- coding: utf-8 -*-
"""Answer-only Agentic-RAG evaluation runner for 2017-2021 NNLE nurse exams.

Runs the four-component Agentic-RAG pipeline (routing -> retrieval -> generation
qwen3.5:9b -> safety review qwen3.5:4b) in answer-only mode on the 2017-2021
nursing licensure multiple-choice exams. For each item the system receives the
stem and options and outputs only a single option label. The safety reviewer
re-checks answer correctness and evidence presence and marks image-required
items as null (unanswered). This answer-only evaluation uses the same four
modules as the debriefing system, with an evaluation-specific single-label
output contract.

Usage:
    python run_nnle_agentic_answer_only.py [--slug run1] [--resume] [--log-every 20]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import main


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "LLM-Chinese-NMLE" / "data" / "nurse"
OUT_DIR = ROOT / "Results" / "AgenticRAG_Nurse_NMLE"
YEARS = ["2017", "2018", "2019", "2020", "2021"]

ANSWER_RE = re.compile(r"【答案】\s*([A-E])")
SPLIT_RE = re.compile(r"^\s*>>>>>\s*$", re.M)


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def make_logger(path: Path):
    def log(message: str) -> None:
        line = f"[{now()}] {message}"
        print(line, flush=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


def parse_file(path: Path) -> List[Dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    parts = [part.strip() for part in SPLIT_RE.split(text) if part.strip()]
    rows: List[Dict[str, str]] = []
    for idx, part in enumerate(parts, start=1):
        ans = ANSWER_RE.search(part)
        if not ans:
            continue
        body = part[: ans.start()].strip()
        first = next((line.strip() for line in body.splitlines() if line.strip()), "")
        match = re.match(r"^(\d+)\.\s*", first)
        rows.append({
            "year": path.stem,
            "qid": match.group(1) if match else str(idx),
            "body": body,
            "gold": ans.group(1),
        })
    return rows


def csv_question(body: str) -> str:
    return body.replace("\r", " ").replace("\n", " | ")


def run_one(row: Dict[str, str]) -> Dict[str, object]:
    t0 = time.time()
    try:
        label, sources, route_info, usage, gen_label = main.run_answer_only_mcq(row["body"])
        elapsed = time.time() - t0
        review = (route_info.get("security_reviews") or [{}])[0]
        return {
            "year": row["year"],
            "qid": row["qid"],
            "gold": row["gold"],
            "gen_label": gen_label or "",
            "label": label or "",
            "image_required": bool(review.get("image_required")),
            "has_evidence": bool(review.get("has_evidence")),
            "answer_correct_review": review.get("answer_correct"),
            "correct": bool(label) and label.upper() == row["gold"].upper(),
            "unanswered": not label,
            "elapsed_s": round(elapsed, 3),
            "tokens": int((usage or {}).get("total_tokens") or 0),
            "prompt_tokens": int((usage or {}).get("prompt_tokens") or 0),
            "completion_tokens": int((usage or {}).get("completion_tokens") or 0),
            "route": route_info.get("retrieval_mode", ""),
            "task_type": route_info.get("task_type", ""),
            "sources": sources[:3],
            "error": "",
        }
    except Exception as exc:
        elapsed = time.time() - t0
        return {
            "year": row["year"],
            "qid": row["qid"],
            "gold": row["gold"],
            "gen_label": "",
            "label": "",
            "image_required": False,
            "has_evidence": False,
            "answer_correct_review": None,
            "correct": False,
            "unanswered": True,
            "elapsed_s": round(elapsed, 3),
            "tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "route": "",
            "task_type": "",
            "sources": [],
            "error": repr(exc),
        }


def load_completed(jsonl_path: Path) -> Dict[Tuple[str, str], Dict[str, object]]:
    done: Dict[Tuple[str, str], Dict[str, object]] = {}
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            done[(str(rec.get("year")), str(rec.get("qid")))] = rec
    return done


def summarize(year: str, records: List[Dict[str, object]]) -> Dict[str, object]:
    q = len(records)
    answered = sum(1 for r in records if not r["unanswered"])
    unanswered = q - answered
    correct = sum(1 for r in records if r["correct"])
    wrong = answered - correct
    elapsed = sum(r["elapsed_s"] for r in records)
    tokens = sum(r["tokens"] for r in records)
    image_nulls = sum(1 for r in records if r["image_required"])
    return {
        "year": year,
        "questions": q,
        "answered": answered,
        "unanswered": unanswered,
        "image_required_nulls": image_nulls,
        "correct": correct,
        "wrong": wrong,
        "accuracy_answered": round(correct / answered, 6) if answered else 0.0,
        "accuracy_all": round(correct / q, 6) if q else 0.0,
        "elapsed_s": round(elapsed, 3),
        "sec_per_question": round(elapsed / q, 6) if q else 0.0,
        "tokens": tokens,
        "calls": answered,
    }


def print_table(per_year: List[Dict[str, object]], total: Dict[str, object], label: str) -> None:
    print(flush=True)
    print(f"{label}")
    header = ["年份", "题数", "已答", "未答", "正确", "错误", "正确率", "耗时(s)", "秒/题", "token", "调用"]
    print("\t".join(header))
    for s in per_year:
        print("\t".join([
            str(s["year"]),
            str(s["questions"]),
            str(s["answered"]),
            str(s["unanswered"]),
            str(s["correct"]),
            str(s["wrong"]),
            f"{s['accuracy_all']*100:.2f}%",
            f"{s['elapsed_s']:.1f}",
            f"{s['sec_per_question']:.3f}",
            str(s["tokens"]),
            str(s["calls"]),
        ]))
    print("\t".join([
        "合计",
        str(total["questions"]),
        str(total["answered"]),
        str(total["unanswered"]),
        str(total["correct"]),
        str(total["wrong"]),
        f"{total['accuracy_all']*100:.2f}%",
        f"{total['elapsed_s']:.1f}",
        f"{total['sec_per_question']:.3f}",
        str(total["tokens"]),
        str(total["calls"]),
    ]))


def main_run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slug", default="run1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"agentic_answer_only_{args.slug}_2017_2021"
    log_path = OUT_DIR / f"{tag}.log"
    csv_path = OUT_DIR / f"{tag}_results.csv"
    jsonl_path = OUT_DIR / f"{tag}_per_question.jsonl"
    summary_path = OUT_DIR / f"{tag}_summary.json"
    log = make_logger(log_path)

    rows: List[Dict[str, str]] = []
    for y in YEARS:
        p = BASE / f"{y}.txt"
        rows.extend(parse_file(p))
    log(f"Total parsed items: {len(rows)}")

    done = load_completed(jsonl_path) if args.resume else {}
    log(f"Completed rows available for resume: {len(done)}")

    log("Initializing Agentic-RAG components (FAISS/BM25/rerank + qwen3.5:9b + qwen3.5:4b reviewer)")
    main.initialize_components()
    log("Components loaded")

    fields = ["year", "qid", "gold", "gen_label", "label", "correct", "unanswered",
              "image_required", "has_evidence", "answer_correct_review", "elapsed_s",
              "tokens", "prompt_tokens", "completion_tokens", "route", "task_type",
              "error", "question", "sources"]
    csv_file = csv_path.open("w", encoding="utf-8-sig", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=fields)
    writer.writeheader()

    all_records: List[Dict[str, object]] = []
    processed = 0
    t_start = time.time()
    with jsonl_path.open("a", encoding="utf-8") as jf:
        for row in rows:
            key = (row["year"], row["qid"])
            if key in done:
                rec = done[key]
            else:
                rec = run_one(row)
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                jf.flush()
            all_records.append(rec)
            writer.writerow({
                "year": rec["year"], "qid": rec["qid"], "gold": rec["gold"],
                "gen_label": rec["gen_label"], "label": rec["label"],
                "correct": rec["correct"], "unanswered": rec["unanswered"],
                "image_required": rec["image_required"], "has_evidence": rec["has_evidence"],
                "answer_correct_review": rec["answer_correct_review"],
                "elapsed_s": rec["elapsed_s"], "tokens": rec["tokens"],
                "prompt_tokens": rec["prompt_tokens"],
                "completion_tokens": rec["completion_tokens"],
                "route": rec["route"], "task_type": rec["task_type"],
                "error": rec["error"], "question": csv_question(row["body"]),
                "sources": json.dumps(rec["sources"], ensure_ascii=False),
            })
            csv_file.flush()
            processed += 1
            if processed % args.log_every == 0:
                elapsed_min = (time.time() - t_start) / 60.0
                log(f"Processed {processed}/{len(rows)}; elapsed {elapsed_min:.1f} min")
    csv_file.close()

    per_year: List[Dict[str, object]] = []
    for y in YEARS:
        yr_records = [r for r in all_records if r["year"] == y]
        per_year.append(summarize(y, yr_records))
    total = summarize("total", all_records)
    total["year"] = "total"

    summary = {"per_year": per_year, "total": total}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log("SUMMARY " + json.dumps(summary, ensure_ascii=False))
    print_table(per_year, total, f"Agentic-RAG answer-only (qwen3.5:9b + reviewer qwen3.5:4b) slug={args.slug}")
    log(f"Results saved: {csv_path}")
    log(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main_run()
