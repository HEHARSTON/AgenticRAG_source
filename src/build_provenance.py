# -*- coding: utf-8 -*-
"""
构建 实体 -> 来源段落(provenance) 索引。
源三元组 JSON 的每个 text 节点带 content(来源段落)和从中抽取的 result(三元组)。
本脚本把每个 content 段落映射到共享语料 data_splits.json 的 passage_id(用 dense 最近邻),
并据此建立 node_name -> [passage_id,...] 的 provenance 索引,供 GraphRAG 直接取来源段。
输出路径由NEKG_PROVENANCE_PATH配置。
"""
import collections
import glob
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path_from_env(name: str, default: str) -> Path:
    path = Path(os.environ.get(name, default))
    return path if path.is_absolute() else REPO_ROOT / path


JSON_DIR = repo_path_from_env("NEKG_JSON_DIR", "private_data/NEKG/json")
OUT = repo_path_from_env("NEKG_PROVENANCE_PATH", "private_data/NEKG/node_provenance.json")

# 1) 收集 (content, 该段落涉及的节点名集合)
contents = []
for f in glob.glob(str(JSON_DIR / "*.json")):
    d = json.load(open(f, encoding="utf-8"))
    def collect(n):
        if isinstance(n, dict):
            if n.get("type") == "text" and n.get("result") and n.get("content"):
                names = set()
                for t in n["result"]:
                    s = (t.get("subject") or "").strip()
                    o = (t.get("object") or "").strip()
                    for x in (s, o):
                        if x and len(x) <= 60:
                            names.add(x)
                if names:
                    contents.append((n["content"].strip(), names))
            for v in n.values():
                if isinstance(v, (list, dict)):
                    collect(v)
        elif isinstance(n, list):
            for i in n:
                collect(i)
    collect(d)
print("content 段落数:", len(contents))

# 2) 每个 content -> 最近的 corpus passage_id(dense)
data = json.load(open(REPO_ROOT / "data_splits.json", encoding="utf-8"))
from faiss_retriever import FaissRetriever
faiss = FaissRetriever(str(REPO_ROOT / "pre_train_model" / "m3e-large"), data)

node_prov = collections.defaultdict(list)   # name -> [pid,...]
import time
t0 = time.time()
for i, (content, names) in enumerate(contents, 1):
    res = faiss.GetTopK(content[:480], 1)
    if not res:
        continue
    pid = (res[0][0].metadata or {}).get("id")
    if pid is None:
        continue
    for nm in names:
        if pid not in node_prov[nm]:
            node_prov[nm].append(pid)
    if i % 300 == 0:
        print(f"  {i}/{len(contents)} ({time.time()-t0:.0f}s)")

# 3) 保存(每个节点最多保留前若干来源段)
node_prov = {k: v[:8] for k, v in node_prov.items()}
OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump(node_prov, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
print(f"写出 {OUT}: {len(node_prov)} 个节点有 provenance, 用时 {time.time()-t0:.0f}s")
