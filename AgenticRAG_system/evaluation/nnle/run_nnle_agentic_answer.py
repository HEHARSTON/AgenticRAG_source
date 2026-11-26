"""Run the 2017–2021 NNLE answer-only benchmark.

Intent routing, hybrid retrieval, and generation stay active. The anti-leakage
security module is disabled. Outputs that are not a single option label remain
in the denominator and are scored incorrect.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import main


BASE = ROOT / "LLM-Chinese-NMLE" / "data" / "nurse"
OUT_DIR = ROOT / "Results" / "AgenticRAG_Nurse_NMLE"
YEARS = ("2017", "2018", "2019", "2020", "2021")
ANSWER_RE = re.compile(r"【答案】\s*([A-E])")
SPLIT_RE = re.compile(r"^\s*>>>>>\s*$", re.M)
# Table 2 API-equivalent proxy for the locally deployed Qwen models.
# Replace these rates with another tariff through the environment when needed.
INPUT_USD_PER_MILLION = float(os.environ.get("LOCAL_QWEN_INPUT_USD_PER_MILLION", "0.028"))
OUTPUT_USD_PER_MILLION = float(os.environ.get("LOCAL_QWEN_OUTPUT_USD_PER_MILLION", "0.278"))
CSV_FIELDS = (
    "year", "qid", "gold", "label", "correct", "unanswered", "elapsed_s",
    "routing_calls", "routing_failed_calls", "routing_prompt_tokens", "routing_completion_tokens",
    "generation_calls", "generation_failed_calls", "generation_prompt_tokens", "generation_completion_tokens",
    "tokens", "prompt_tokens", "completion_tokens", "calls", "failed_calls",
    "input_cost_usd", "output_cost_usd", "cost_usd",
    "route", "task_type", "error", "error_type", "sources",
)


def make_logger(path: Path):
    def log(message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    return log


def parse_file(path: Path) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    parts = [part.strip() for part in SPLIT_RE.split(text) if part.strip()]
    rows = []
    for index, part in enumerate(parts, start=1):
        answer = ANSWER_RE.search(part)
        if not answer:
            continue
        body = part[:answer.start()].strip()
        question_number = re.match(r"(\d+)\.\s*", body)
        rows.append({
            "year": path.stem,
            "qid": question_number.group(1) if question_number else str(index),
            "body": body,
            "gold": answer.group(1),
        })
    return rows


def empty_usage() -> dict:
    return {
        "calls": 0,
        "failed_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


def usage_cost(prompt_tokens: int, completion_tokens: int) -> tuple[float, float]:
    input_cost = prompt_tokens / 1_000_000 * INPUT_USD_PER_MILLION
    output_cost = completion_tokens / 1_000_000 * OUTPUT_USD_PER_MILLION
    return input_cost, output_cost


def public_source_ids(sources) -> list[str]:
    found = []
    for source in sources or []:
        match = re.search(r"qid\s*=\s*([A-Za-z0-9_-]+)", str(source), re.I)
        if match:
            token = f"qid={match.group(1)}"
            if token not in found:
                found.append(token)
    return found


def run_one(row: dict[str, str]) -> dict:
    start = time.perf_counter()
    record = {
        "year": row["year"],
        "qid": row["qid"],
        "gold": row["gold"],
        "label": "",
        "correct": False,
        "unanswered": True,
        "routing_calls": 0,
        "routing_failed_calls": 0,
        "routing_prompt_tokens": 0,
        "routing_completion_tokens": 0,
        "generation_calls": 0,
        "generation_failed_calls": 0,
        "generation_prompt_tokens": 0,
        "generation_completion_tokens": 0,
        "tokens": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "calls": 0,
        "failed_calls": 0,
        "input_cost_usd": 0.0,
        "output_cost_usd": 0.0,
        "cost_usd": 0.0,
        "route": "",
        "task_type": "",
        "sources": [],
        "error": "",
        "error_type": "",
    }
    routing_usage = empty_usage()
    generation_usage = empty_usage()
    phase = "setup"
    try:
        phase = "routing"
        main.llm.begin_usage_window()
        route = main.build_debrief_route(
            stage="mcq_answer_only", exam_content=row["body"]
        )
        routing_usage = _window_usage(main.llm)
        phase = "generation"
        evidence, sources = main.debrief_retrieve(route)
        if route.retrieval_mode == main.BYPASS_RETRIEVAL:
            evidence = ""
        route_info = route.as_dict()
        prompt = main.ANSWER_ONLY_PROMPT.format(
            routing_decision=json.dumps(
                {
                    "task_type": route_info.get("task_type"),
                    "retrieval_mode": route_info.get("retrieval_mode"),
                },
                ensure_ascii=False,
            ),
            exam_content=row["body"] or "(none)",
            retrieved_evidence=evidence or "(no retrieved evidence)",
        )
        main.llm.begin_usage_window()
        output = main.llm.infer([prompt])[0]
        generation_usage = _window_usage(main.llm)
        label = main._valid_option_label(output)
        _apply_usage(record, routing_usage, generation_usage)
        record.update(
            label=label,
            correct=label == row["gold"],
            unanswered=not label,
            route=route_info.get("retrieval_mode", ""),
            task_type=route_info.get("task_type", ""),
            sources=public_source_ids(sources),
        )
    except Exception as exc:
        if phase == "routing":
            routing_usage = _window_usage(main.llm)
        elif phase == "generation":
            generation_usage = _window_usage(main.llm)
        _apply_usage(record, routing_usage, generation_usage)
        record["error"] = type(exc).__name__
        record["error_type"] = (
            "model_call" if isinstance(exc, (requests.RequestException, TimeoutError)) else "program"
        )
        record["unanswered"] = True
    record["elapsed_s"] = round(time.perf_counter() - start, 3)
    return record


def _window_usage(model) -> dict:
    if model is None or not hasattr(model, "usage_since_window"):
        return empty_usage()
    try:
        return model.usage_since_window()
    except Exception:
        return empty_usage()


def _apply_usage(record: dict, routing_usage: dict, generation_usage: dict) -> None:
    prompt_tokens = int(routing_usage["prompt_tokens"]) + int(generation_usage["prompt_tokens"])
    completion_tokens = int(routing_usage["completion_tokens"]) + int(generation_usage["completion_tokens"])
    input_cost, output_cost = usage_cost(prompt_tokens, completion_tokens)
    record.update(
        routing_calls=routing_usage["calls"],
        routing_failed_calls=routing_usage["failed_calls"],
        routing_prompt_tokens=routing_usage["prompt_tokens"],
        routing_completion_tokens=routing_usage["completion_tokens"],
        generation_calls=generation_usage["calls"],
        generation_failed_calls=generation_usage["failed_calls"],
        generation_prompt_tokens=generation_usage["prompt_tokens"],
        generation_completion_tokens=generation_usage["completion_tokens"],
        tokens=int(routing_usage["total_tokens"]) + int(generation_usage["total_tokens"]),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        calls=int(routing_usage["calls"]) + int(generation_usage["calls"]),
        failed_calls=int(routing_usage["failed_calls"]) + int(generation_usage["failed_calls"]),
        input_cost_usd=round(input_cost, 8),
        output_cost_usd=round(output_cost, 8),
        cost_usd=round(input_cost + output_cost, 8),
    )


def load_completed(path: Path) -> dict:
    if not path.exists():
        return {}
    completed = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
                completed[row["year"], row["qid"]] = row
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return completed


def summarize(year: str, records: list[dict]) -> dict:
    questions = len(records)
    answered = sum(not row["unanswered"] for row in records)
    correct = sum(row["correct"] for row in records)
    elapsed = sum(row["elapsed_s"] for row in records)
    return {
        "year": year,
        "questions": questions,
        "answered": answered,
        "unanswered": questions - answered,
        "correct": correct,
        "wrong": answered - correct,
        "accuracy_answered": round(correct / answered, 6) if answered else 0.0,
        "accuracy_all": round(correct / questions, 6) if questions else 0.0,
        "elapsed_s": round(elapsed, 3),
        "sec_per_question": round(elapsed / questions, 6) if questions else 0.0,
        "tokens": sum(int(row.get("tokens") or 0) for row in records),
        "prompt_tokens": sum(int(row.get("prompt_tokens") or 0) for row in records),
        "completion_tokens": sum(int(row.get("completion_tokens") or 0) for row in records),
        "routing_calls": sum(int(row.get("routing_calls") or 0) for row in records),
        "generation_calls": sum(int(row.get("generation_calls") or 0) for row in records),
        "calls": sum(int(row.get("calls") or 0) for row in records),
        "failed_calls": sum(int(row.get("failed_calls") or 0) for row in records),
        "cost_usd": round(sum(float(row.get("cost_usd") or 0) for row in records), 8),
    }


def print_table(summaries: list[dict], slug: str) -> None:
    print(f"\nAgentic-RAG answer-only slug={slug}")
    print("年份\t题数\t已答\t未答\t正确\t错误\t正确率\t耗时(s)\t秒/题\ttoken\t路由调用\t生成调用\t失败调用\t费用")
    for row in summaries:
        year = "合计" if row["year"] == "total" else row["year"]
        print(
            year, row["questions"], row["answered"], row["unanswered"],
            row["correct"], row["wrong"], f"{row['accuracy_all']:.2%}",
            f"{row['elapsed_s']:.1f}", f"{row['sec_per_question']:.3f}",
            row["tokens"], row["routing_calls"], row["generation_calls"],
            row["failed_calls"], f"{row['cost_usd']:.6f}", sep="\t",
        )


def main_run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slug", default="run1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()
    if args.log_every < 1:
        parser.error("--log-every must be at least 1")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"agentic_answer_only_no_review_{args.slug}_2017_2021"
    log = make_logger(OUT_DIR / f"{tag}.log")
    csv_path = OUT_DIR / f"{tag}_results.csv"
    jsonl_path = OUT_DIR / f"{tag}_per_question.jsonl"
    summary_path = OUT_DIR / f"{tag}_summary.json"

    rows = [row for year in YEARS for row in parse_file(BASE / f"{year}.txt")]
    completed = load_completed(jsonl_path) if args.resume else {}
    log(f"Total parsed items: {len(rows)}; available for resume: {len(completed)}")
    if any((row["year"], row["qid"]) not in completed for row in rows):
        log("Initializing retrieval and generation components")
        main.initialize_components()

    records_by_year = {year: [] for year in YEARS}
    all_records = []
    start = time.perf_counter()
    jsonl_mode = "a" if args.resume else "w"
    with (
        csv_path.open("w", encoding="utf-8-sig", newline="") as csv_stream,
        jsonl_path.open(jsonl_mode, encoding="utf-8") as jsonl_stream,
    ):
        writer = csv.DictWriter(
            csv_stream, fieldnames=CSV_FIELDS, extrasaction="ignore", restval="",
        )
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            key = (row["year"], row["qid"])
            record = completed.get(key)
            if record is None:
                record = run_one(row)
                jsonl_stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                jsonl_stream.flush()
            all_records.append(record)
            records_by_year[row["year"]].append(record)
            writer.writerow({
                **record,
                "sources": json.dumps(record.get("sources") or [], ensure_ascii=False),
            })
            if index % args.log_every == 0:
                elapsed_min = (time.perf_counter() - start) / 60
                log(f"Processed {index}/{len(rows)}; elapsed {elapsed_min:.1f} min")

    per_year = [summarize(year, records) for year, records in records_by_year.items()]
    total = summarize("total", all_records)
    summary = {"per_year": per_year, "total": total}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log("SUMMARY " + json.dumps(summary, ensure_ascii=False))
    print_table([*per_year, total], args.slug)
    log(f"Results saved: {csv_path}")
    log(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main_run()
