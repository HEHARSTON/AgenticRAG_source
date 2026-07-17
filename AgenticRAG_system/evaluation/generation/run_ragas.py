# -*- coding: utf-8 -*-
"""
用 RAGAS 评估Agentic-RAG的生成质量(faithfulness / answer relevancy / context precision / context recall)。
- 评价语料包含300道试题,检索上下文固定为完整Agentic-RAG检索流程生成的top-k段落;
- 生成答案使用可切换的底座模型(--model);
- RAGAS 评审 LLM 固定为 glm-5,temperature=0.2,k=10,嵌入用本地 m3e。
结果追加写入 ragas_scores.csv(每个底座一行)。

运行示例:
  python run_ragas.py --model deepseek-chat --tag deepseek
  python run_ragas.py --model qwen-plus --base-url https://dashscope... --api-key sk-xxx --tag qwen
"""
import os, sys, csv, json, argparse, types, time, random, warnings, collections
warnings.filterwarnings("ignore")
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# RAGAS可选依赖的兼容适配
def _stub(modname, attrs):
    m = types.ModuleType(modname)
    for a in attrs:
        setattr(m, a, type(a, (), {}))
    sys.modules[modname] = m
_stub("langchain_community.chat_models.vertexai", ["ChatVertexAI"])
import langchain_community.llms as _l
if not hasattr(_l, "VertexAI"):
    _l.VertexAI = type("VertexAI", (), {})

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

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "deepseek-chat"), help="生成底座模型")
ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"), help="生成底座 base_url")
ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
ap.add_argument("--judge", default="glm-5", help="RAGAS 评审 LLM")
ap.add_argument("--judge-base-url", default=os.environ.get("RAGAS_JUDGE_BASE_URL"))
ap.add_argument("--judge-key", default=os.environ.get("RAGAS_JUDGE_API_KEY", os.environ.get("OPENAI_API_KEY")))
ap.add_argument("--judge-temperature", type=float, default=0.2)
ap.add_argument("--queries", default=os.path.join(REPO_ROOT, "private_data", "retrieval_ablation_300.xlsx"))
ap.add_argument(
    "--runs",
    default=os.path.join(REPO_ROOT, "evaluation", "retrieval", "runs_ablation_300", "run_full_agentic_rag.csv"),
)
ap.add_argument("--n", type=int, default=300, help="评价题数")
ap.add_argument("--k", type=int, default=10, help="每题上下文段落数")
ap.add_argument("--tag", default=None, help="该底座的记录标签")
ap.add_argument("--temperature", type=float, default=0.2, help="生成温度(部分模型如 gpt-5 只允许默认值,会自动回退)")
ap.add_argument("--backend-format", default="openai", choices=["openai", "anthropic"],
                help="生成底座调用格式;anthropic 走原生 Messages API(绕开中转的 OpenAI 路由过滤)")
ap.add_argument("--out", default=BASE + "/ragas_scores.csv")
args = ap.parse_args()
TAG = args.tag or args.model

# ---- 1) 构建数据集:question + Agentic-RAG contexts + ground_truth ----
import openpyxl
ws = openpyxl.load_workbook(args.queries).active
h = {c.value: i for i, c in enumerate(ws[1])}
qrows = [(r[h["qid"]], r[h["query"]], r[h["answer"]]) for r in ws.iter_rows(min_row=2, values_only=True)
         if r[h["qid"]] and r[h["answer"]]]                # 仅取有参考答案的题
ctx = collections.defaultdict(list)
for r in csv.DictReader(open(args.runs, encoding="utf-8-sig")):
    ctx[r["qid"]].append((int(r["rank"]), r["passage_text"]))
data = [(qid, q, str(ans), [t for _, t in sorted(ctx.get(qid, []))[:args.k]]) for qid, q, ans in qrows if ctx.get(qid)]
random.Random(2026).shuffle(data)
data = data[:args.n]
print(f"评估样本: {len(data)} 题 | 生成底座: {args.model} | 评审: {args.judge} | k={args.k}")

# ---- 2) 用底座生成 RAG 答案 ----
from openai import OpenAI
gen = OpenAI(api_key=args.api_key, base_url=args.base_url)
def answer(q, contexts):
    ref = "\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
    prompt = (f"你是护理 AI 助手。请仅依据下列参考资料回答问题。"
              f"用一句完整的话作答:复述问题要点并给出明确结论,不要只回复选项字母或单个词。使用中文。\n"
              f"参考资料:\n{ref}\n\n问题:{q}\n回答:")
    if args.backend_format == "anthropic":      # 原生 Messages API,绕开中转过滤
        import requests
        url = args.base_url.rstrip("/") + "/v1/messages"
        hd = {"x-api-key": args.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        base = {"model": args.model, "max_tokens": 1024, "messages": [{"role": "user", "content": prompt}]}
        for body in ({**base, "temperature": args.temperature}, base):   # 兼容不接受temperature参数的端点
            j = requests.post(url, headers=hd, json=body, timeout=120).json()
            if j.get("content"):
                return j["content"][0]["text"].strip()
        return ""
    kw = {"model": args.model, "messages": [{"role": "user", "content": prompt}]}
    try:
        r = gen.chat.completions.create(temperature=args.temperature, **kw)
    except Exception:
        r = gen.chat.completions.create(**kw)   # 部分模型只允许默认 temperature
    return (r.choices[0].message.content or "").strip()

t0 = time.time(); samples = []; blocked = []
from ragas import EvaluationDataset, SingleTurnSample
for i, (qid, q, ans, contexts) in enumerate(data, 1):
    try:
        resp = answer(q, contexts)
    except Exception:
        resp = ""
    if not resp.strip():                       # 空答/被中转拦截 -> 不计入评分(避免 0 拖累)
        blocked.append(qid); continue
    samples.append(SingleTurnSample(user_input=q, retrieved_contexts=contexts, response=resp, reference=ans))
    if i % 10 == 0: print(f"  生成 {i}/{len(data)} ({time.time()-t0:.0f}s)")
print(f"有效样本 {len(samples)} / {len(data)}  (被拦/空答 {len(blocked)}: {blocked})")
dataset = EvaluationDataset(samples=samples)

# ---- 3) 配置 RAGAS(评审 LLM + m3e 嵌入) ----
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference, LLMContextRecall
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
judge_llm = LangchainLLMWrapper(ChatOpenAI(model=args.judge, api_key=args.judge_key,
                                           base_url=args.judge_base_url,
                                           temperature=args.judge_temperature))
emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(
        model_name=os.path.join(REPO_ROOT, "pre_train_model", "m3e-large"), model_kwargs={"device": "cuda"}))
# strictness=1:多数 OpenAI 兼容后端(含 DeepSeek)只支持 n=1,避免 ResponseRelevancy 请求 n=3 报错
metrics = [Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithReference(), LLMContextRecall()]

print("RAGAS 评分中…")
result = evaluate(dataset=dataset, metrics=metrics, llm=judge_llm, embeddings=emb, show_progress=True)
df = result.to_pandas()
metric_cols = [c for c in df.columns if c in
               ("faithfulness", "answer_relevancy", "response_relevancy",
                "llm_context_precision_with_reference", "context_precision",
                "context_recall", "llm_context_recall")]
scores = {c: float(df[c].mean()) for c in metric_cols}
print("\n=== RAGAS 分数 (底座 = %s, 有效n=%d, 被拦=%d) ===" % (TAG, len(samples), len(blocked)))
for k, v in scores.items(): print(f"  {k:<38} {v:.4f}")

# ---- 4) 追加记录 ----
row = {"tag": TAG, "backbone_model": args.model, "judge": args.judge, "n_eff": len(samples),
       "blocked": len(blocked), "k": args.k, "time": time.strftime("%Y-%m-%d %H:%M"), **scores}
write_header = not os.path.exists(args.out)
keys = ["tag", "backbone_model", "judge", "n_eff", "blocked", "k", "time"] + metric_cols
with open(args.out, "a", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    if write_header: w.writeheader()
    w.writerow({k: row.get(k, "") for k in keys})
print(f"\n已追加记录 -> {args.out}")
