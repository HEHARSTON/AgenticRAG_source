# -*- coding: utf-8 -*-
"""
多个底座「共同有效题」子集的RAGAS重算。
两阶段:
  gen   : 对某底座生成全部300题答案并缓存到 ragas_answers_<tag>.json(被拦/空答记为 "");
  score : 取所有指定底座均非空的共同qid子集,对每个底座在同一子集上重算RAGAS,
          写入 ragas_scores_common.csv 并打印三线表。
评审 LLM 固定为 glm-5,temperature=0.2,k=10,嵌入用本地 m3e。
"""
import hashlib
import os, sys, csv, json, argparse, types, time, collections, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

def _stub(modname, attrs):
    m = types.ModuleType(modname)
    for a in attrs: setattr(m, a, type(a, (), {}))
    sys.modules[modname] = m
_stub("langchain_community.chat_models.vertexai", ["ChatVertexAI"])
import langchain_community.llms as _l
if not hasattr(_l, "VertexAI"): _l.VertexAI = type("VertexAI", (), {})

BASE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE, "..", ".."))
def load_env():
    for p in (os.path.join(REPO_ROOT, ".env"), os.path.join(BASE, ".env")):
        if os.path.isfile(p):
            for ln in open(p, encoding="utf-8"):
                ln = ln.strip()
                if ln and not ln.startswith("#") and "=" in ln:
                    k, _, v = ln.partition("="); os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
load_env()

QUERIES = os.path.join(REPO_ROOT, "private_data", "retrieval_ablation_300.xlsx")
RUNS = os.path.join(
    REPO_ROOT,
    "evaluation",
    "retrieval",
    "runs_ablation_300",
    "run_full_agentic_rag.csv",
)
K = 10

def load_data():
    import openpyxl
    ws = openpyxl.load_workbook(QUERIES).active
    h = {c.value: i for i, c in enumerate(ws[1])}
    qrows = [(r[h["qid"]], r[h["query"]], r[h["answer"]]) for r in ws.iter_rows(min_row=2, values_only=True)
             if r[h["qid"]] and r[h["answer"]]]
    ctx = collections.defaultdict(list)
    for r in csv.DictReader(open(RUNS, encoding="utf-8-sig")):
        ctx[r["qid"]].append((int(r["rank"]), r["passage_text"]))
    out = {}
    for qid, q, ans in qrows:
        if ctx.get(qid):
            out[qid] = (q, str(ans), [t for _, t in sorted(ctx[qid])[:K]])
    return out

def reasoning_extra_body(model: str) -> dict:
    """Match the reasoning setting reported for each evaluated model."""
    name = (model or "").lower()
    if "kimi-k3.1-pro" in name:
        return {"enable_thinking": True, "reasoning_effort": "max"}
    high_effort = (
        "gpt-5.5",
        "claude-opus-4.8",
        "gemini-3.1-pro",
        "deepseek-v4-pro",
        "llama-3.3-70b",
        "qwen3.6-plus",
        "grok-4.7",
    )
    if any(item in name for item in high_effort):
        return {"reasoning_effort": "high"}
    return {}


PROMPT_INSTRUCTIONS = (
    "请作为护理教育考后复盘系统的生成模块，仅依据下列参考资料回答。\n"
    "回答须紧扣复盘任务并说明相关护理概念；不要编造参考资料之外的事实，"
    "不要复述受保护的试题原文或答案。使用中文，给出完整、可核对的回答。\n"
    "参考资料:\n{references}\n\n问题:{question}\n回答:"
)


def make_prompt(q, contexts):
    ref = "\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
    return PROMPT_INSTRUCTIONS.format(references=ref, question=q)


def checkpoint_fingerprint(qids, data, responses, judge, judge_temperature, k) -> str:
    """Fingerprint questions, model outputs, the prompt, and the judge setup."""
    samples = []
    for qid in qids:
        question, reference, contexts = data[qid]
        samples.append({
            "qid": str(qid),
            "user_input": question,
            "reference": reference,
            "contexts": list(contexts),
            "response": responses.get(qid, responses.get(str(qid), "")),
        })
    payload = {
        "qids": [str(qid) for qid in qids],
        "samples": samples,
        "judge": judge,
        "judge_temperature": judge_temperature,
        "k": k,
        "prompt_instructions": PROMPT_INSTRUCTIONS,
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()

# ---------------- gen ----------------
def cmd_gen(a):
    data = load_data()
    print(f"[gen {a.tag}] 题数={len(data)}  format={a.backend_format}  model={a.model}")
    ans = {}
    if a.backend_format == "anthropic":
        import requests
        url = a.base_url.rstrip("/") + "/v1/messages"
        hd = {"x-api-key": a.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        def call(prompt):
            base = {"model": a.model, "max_tokens": 1024, "messages": [{"role": "user", "content": prompt}]}
            extra = reasoning_extra_body(a.model)
            bodies = []
            if extra:
                bodies.append({**base, "temperature": a.temperature, "extra_body": extra})
            bodies.extend(({**base, "temperature": a.temperature}, base))
            for body in bodies:
                try:
                    j = requests.post(url, headers=hd, json=body, timeout=120).json()
                    if j.get("content"): return j["content"][0]["text"].strip()
                except Exception: pass
            return ""
    else:
        from openai import OpenAI
        gen = OpenAI(api_key=a.api_key, base_url=a.base_url)
        def call(prompt):
            kw = {"model": a.model, "messages": [{"role": "user", "content": prompt}]}
            extra = reasoning_extra_body(a.model)
            attempts = []
            if extra:
                attempts.append({**kw, "temperature": a.temperature, "extra_body": extra})
            attempts.extend(({**kw, "temperature": a.temperature}, kw))
            for payload in attempts:
                try:
                    temperature = payload.pop("temperature", None)
                    if temperature is None:
                        response = gen.chat.completions.create(**payload)
                    else:
                        response = gen.chat.completions.create(temperature=temperature, **payload)
                    return (response.choices[0].message.content or "").strip()
                except Exception:
                    continue
            return ""
    t0 = time.time(); blocked = []
    for i, (qid, (q, ref, ctx)) in enumerate(sorted(data.items()), 1):
        r = call(make_prompt(q, ctx))
        ans[qid] = r
        if not r.strip(): blocked.append(qid)
        if i % 10 == 0: print(f"  {i}/{len(data)} ({time.time()-t0:.0f}s)  被拦至今={len(blocked)}")
    out = BASE + f"/ragas_answers_{a.tag}.json"
    json.dump(ans, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"[gen {a.tag}] 完成: 非空 {len(data)-len(blocked)}/{len(data)}  被拦 {len(blocked)}: {blocked}\n  -> {out}")

# ---------------- score ----------------
def cmd_score(a):
    data = load_data()
    tags = [t.strip() for t in a.tags.split(",") if t.strip()]
    cache = {}
    for t in tags:
        p = BASE + f"/ragas_answers_{t}.json"
        if not os.path.isfile(p): sys.exit(f"缺少 {p};请先对 {t} 跑 gen")
        cache[t] = json.load(open(p, encoding="utf-8"))
    # 共同有效qid:所有指定底座均生成了非空答案
    common = [qid for qid in sorted(data) if all(cache[t].get(qid, "").strip() for t in tags)]
    def nonempty(t): return sum(1 for q in data if cache[t].get(q, "").strip())
    print(f"共同有效题: {len(common)} / {len(data)}  (各底座非空 = "
          + ", ".join(f"{t}:{nonempty(t)}" for t in tags) + ")")

    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference, LLMContextRecall
    from ragas.run_config import RunConfig
    from langchain_openai import ChatOpenAI
    from langchain_huggingface import HuggingFaceEmbeddings
    judge_extra = reasoning_extra_body(a.judge)
    judge_kwargs = {"model_kwargs": {"extra_body": judge_extra}} if judge_extra else {}
    judge = LangchainLLMWrapper(ChatOpenAI(model=a.judge, api_key=a.judge_key, base_url=a.judge_base_url,
                                           temperature=a.judge_temperature, timeout=60, max_retries=2,
                                           **judge_kwargs))
    emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(
            model_name=os.path.join(REPO_ROOT, "pre_train_model", "m3e-large"),
            model_kwargs={"device": getattr(a, "emb_device", "cuda")}))
    metrics = [Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithReference(), LLMContextRecall()]
    # 放宽超时、降并发,避免远程 judge 限流导致 TimeoutError -> nan
    run_cfg = RunConfig(timeout=300, max_workers=6, max_retries=5)

    # 逐底座 checkpoint:每个底座算完立刻落盘;重启自动跳过已完成的(段错误可断点续跑)
    ckpt_dir = BASE + f"/ragas_ckpt_{a.judge}"
    os.makedirs(ckpt_dir, exist_ok=True)
    rows = []; perq = []   # perq: 逐题分数(配对显著性检验用)
    for t in tags:
        cpath = ckpt_dir + f"/{t}.json"
        fingerprint = checkpoint_fingerprint(
            common, data, cache[t], a.judge, a.judge_temperature, K,
        )
        if os.path.isfile(cpath):
            rec = json.load(open(cpath, encoding="utf-8"))
            cached_rows = rec.get("perq", [])
            same_items = [row.get("qid") for row in cached_rows] == [str(qid) for qid in common]
            if rec.get("fingerprint") == fingerprint and same_items and len(cached_rows) == len(common):
                rows.append(rec["agg"]); perq.extend(cached_rows)
                print(f"\n=== RAGAS [{t}] 已有匹配 checkpoint,跳过(n={len(cached_rows)}) ===")
                continue
            print(f"\n=== RAGAS [{t}] checkpoint 与当前题目、输出或评审配置不一致,重新评分 ===")
        samples = [SingleTurnSample(user_input=data[q][0], retrieved_contexts=data[q][2],
                                    response=cache[t][q], reference=data[q][1]) for q in common]
        print(f"\n=== RAGAS [{t}] 共同子集 n={len(samples)} ===")
        res = evaluate(dataset=EvaluationDataset(samples=samples), metrics=metrics,
                       llm=judge, embeddings=emb, show_progress=True, run_config=run_cfg)
        df = res.to_pandas()
        mc = [c for c in df.columns if c in ("faithfulness","answer_relevancy","response_relevancy",
              "llm_context_precision_with_reference","context_precision","context_recall","llm_context_recall")]
        sc = {c: float(df[c].mean()) for c in mc}
        sd = {c: float(df[c].std()) for c in mc}
        for k, v in sc.items(): print(f"  {k:<38} {v:.4f} ± {sd[k]:.4f}")
        agg = {"tag": t, "judge": a.judge, "n_common": len(samples), "k": K,
               "time": time.strftime("%Y-%m-%d %H:%M"),
               **{c: sc[c] for c in mc}, **{c+"_sd": sd[c] for c in mc}}
        pq = [{"tag": t, "qid": str(q), **{c: float(df[c].iloc[qi]) for c in mc}}
              for qi, q in enumerate(common)]
        json.dump(
            {"fingerprint": fingerprint, "agg": agg, "perq": pq},
            open(cpath, "w", encoding="utf-8"),
            ensure_ascii=False,
        )
        print(f"  [checkpoint] -> {cpath}")
        rows.append(agg); perq.extend(pq)
    out = BASE + "/ragas_scores_common.csv"
    keys = (["tag","judge","n_common","k","time"]
            + [c for c in rows[0] if c not in ("tag","judge","n_common","k","time")])
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, "") for k in keys})
    print(f"\n已写出 -> {out}")
    # 逐题分数落盘(judge 名带点也安全)
    perq_out = BASE + f"/ragas_perq_{a.judge}.csv"
    pkeys = ["tag", "qid"] + [c for c in perq[0] if c not in ("tag", "qid")]
    with open(perq_out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pkeys); w.writeheader()
        for r in perq: w.writerow({k: r.get(k, "") for k in pkeys})
    print(f"已写出逐题分数 -> {perq_out}")

def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    generate = sub.add_parser("gen")
    generate.add_argument("--tag", required=True)
    generate.add_argument("--model", required=True)
    generate.add_argument("--base-url", required=True)
    generate.add_argument("--api-key", required=True)
    generate.add_argument("--backend-format", default="openai", choices=["openai", "anthropic"])
    generate.add_argument("--temperature", type=float, default=0.2)
    generate.set_defaults(func=cmd_gen)
    score = sub.add_parser("score")
    score.add_argument("--tags", required=True)
    score.add_argument("--judge", default="glm-5")
    score.add_argument("--judge-base-url", default=os.environ.get("RAGAS_JUDGE_BASE_URL"))
    score.add_argument("--judge-key", default=os.environ.get("RAGAS_JUDGE_API_KEY", os.environ.get("OPENAI_API_KEY")))
    score.add_argument("--judge-temperature", type=float, default=0.2)
    score.add_argument("--emb-device", default="cuda", choices=["cuda", "cpu"])
    score.set_defaults(func=cmd_score)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
