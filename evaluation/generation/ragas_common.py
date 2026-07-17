# -*- coding: utf-8 -*-
"""
多个底座「共同有效题」子集的RAGAS重算。
两阶段:
  gen   : 对某底座生成全部300题答案并缓存到 ragas_answers_<tag>.json(被拦/空答记为 "");
  score : 取所有指定底座均非空的共同qid子集,对每个底座在同一子集上重算RAGAS,
          写入 ragas_scores_common.csv 并打印三线表。
评审 LLM 固定为 glm-5,temperature=0.2,k=10,嵌入用本地 m3e。
"""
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

def make_prompt(q, contexts):
    ref = "\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
    return (f"你是护理 AI 助手。请仅依据下列参考资料回答问题。"
            f"用一句完整的话作答:复述问题要点并给出明确结论,不要只回复选项字母或单个词。使用中文。\n"
            f"参考资料:\n{ref}\n\n问题:{q}\n回答:")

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
            for body in ({**base, "temperature": a.temperature}, base):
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
            for use_t in (True, False):
                try:
                    r = gen.chat.completions.create(temperature=a.temperature, **kw) if use_t \
                        else gen.chat.completions.create(**kw)
                    return (r.choices[0].message.content or "").strip()
                except Exception: continue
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
    print("共同 qid:", common)

    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference, LLMContextRecall
    from ragas.run_config import RunConfig
    from langchain_openai import ChatOpenAI
    from langchain_huggingface import HuggingFaceEmbeddings
    # 推理型评审模型 glm-5 默认启用思考模式，单次调用较慢，可能导致 RAGAS 任务超时。
    # enable_thinking=False 关闭思考(8s->3.6s),DashScope 兼容端点接受该参数。
    jkw = {"extra_body": {"enable_thinking": False}} if "dashscope" in (a.judge_base_url or "") else {}
    judge = LangchainLLMWrapper(ChatOpenAI(model=a.judge, api_key=a.judge_key, base_url=a.judge_base_url,
                                           temperature=a.judge_temperature, model_kwargs=jkw,
                                           timeout=60, max_retries=2))  # 单次 60s 超时,卡住快速失败重试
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
        if os.path.isfile(cpath):
            rec = json.load(open(cpath, encoding="utf-8"))
            if len(rec.get("perq", [])) == len(common):
                rows.append(rec["agg"]); perq.extend(rec["perq"])
                print(f"\n=== RAGAS [{t}] 已有 checkpoint,跳过(n={len(rec['perq'])}) ===")
                continue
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
        pq = [{"tag": t, "qid": q, **{c: float(df[c].iloc[qi]) for c in mc}}
              for qi, q in enumerate(common)]   # df 行序 == common 顺序
        json.dump({"agg": agg, "perq": pq}, open(cpath, "w", encoding="utf-8"), ensure_ascii=False)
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

# ---------------- cli ----------------
ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
g = sub.add_parser("gen")
g.add_argument("--tag", required=True); g.add_argument("--model", required=True)
g.add_argument("--base-url", required=True); g.add_argument("--api-key", required=True)
g.add_argument("--backend-format", default="openai", choices=["openai", "anthropic"])
g.add_argument("--temperature", type=float, default=0.2)
g.set_defaults(func=cmd_gen)
s = sub.add_parser("score")
s.add_argument("--tags", required=True)
s.add_argument("--judge", default="glm-5")
s.add_argument("--judge-base-url", default=os.environ.get("RAGAS_JUDGE_BASE_URL"))
s.add_argument("--judge-key", default=os.environ.get("RAGAS_JUDGE_API_KEY", os.environ.get("OPENAI_API_KEY")))
s.add_argument("--judge-temperature", type=float, default=0.2)
s.add_argument("--emb-device", default="cuda", choices=["cuda", "cpu"], help="m3e 嵌入设备;GPU 紧张时用 cpu")
s.set_defaults(func=cmd_score)
a = ap.parse_args()
a.func(a)
