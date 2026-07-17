# -*- coding: utf-8 -*-
"""
Agentic-RAG 的图检索模块，采用实体中心和来源映射引导检索。
  1) 实体链接: 查询中出现的"具体类型"图谱节点作为 seed;
  2) 意图判别: 问"哪些疾病/风险/由X引起" → 跨源/多跳, 取邻居(桥接实体);
                问"X的表现/护理/并发症" → 聚合, 以 seed 自身为主;
  3) 实体→段落: 优先用 node_provenance(建图时记录的来源段 passage_id),
                 没有则退化为语料字面匹配 / dense;
  4) 合并: 按意图把 seed 段落 / 邻居段落排好, 去重返回 top-k。
"""
import collections
import json
import os
from pathlib import Path
import re

SPECIFIC = {"疾病", "药物", "病因与危险因素", "治疗", "并发症", "检查与指标", "解剖与生理"}
STOP = {"临床表现", "症状", "体征", "表现", "疾病", "感染", "并发症", "治疗", "护理",
        "检查", "指标", "病因", "危险因素", "药物", "炎症", "健康教育", "名词解释",
        "评估", "措施", "诊断", "综合征", "因素", "感染病"}

class GraphRAG(object):
    def __init__(self, graph_path, faiss, data, provenance_path=None):
        g = json.load(open(graph_path, encoding="utf-8"))
        self.typ = {n["name"]: n.get("type_zh", "") for n in g["nodes"]}
        self.out = collections.defaultdict(list)
        for e in g["edges"]:
            self.out[e["source"]].append((e.get("rel_zh", e.get("rel")), e["target"]))
        self.names = sorted((n for n in self.typ if len(n) >= 2), key=len, reverse=True)
        self.faiss = faiss
        self.data = [ln.strip("\n").strip() for ln in data]
        self.content2id = {s: i for i, s in enumerate(self.data)}
        configured_provenance = provenance_path or os.environ.get("NEKG_PROVENANCE_PATH")
        provenance = (
            Path(configured_provenance)
            if configured_provenance
            else Path(graph_path).with_name("node_provenance.json")
        )
        try:
            self.prov = json.load(open(provenance, encoding="utf-8"))
        except FileNotFoundError:
            self.prov = {}

    def link(self, query, max_seeds=3):
        seeds, used = [], []
        for name in self.names:
            if name in STOP or self.typ.get(name) not in SPECIFIC:
                continue
            if name in query and not any(name in u for u in used):
                seeds.append(name); used.append(name)
            if len(seeds) >= max_seeds:
                break
        return seeds

    @staticmethod
    def asks_disease(query):
        return bool(re.search(r"哪些疾病|哪些病|什么病|引起.*病|风险|危险因素|与.*有关", query))

    def neighbors(self, seeds, ttype=None, rels=None, cap=10):
        ents = []
        for s in seeds:
            for r, t in self.out.get(s, []):
                if rels and r not in rels:
                    continue
                if ttype and self.typ.get(t) != ttype:
                    continue
                if t not in ents and t not in seeds and t not in STOP:
                    ents.append(t)
        return ents[:cap]

    def _passages_for(self, ent, n=2, minlen=20, maxlen=600):
        # (a) provenance 直接给来源段
        out = []
        for pid in self.prov.get(ent, [])[:n]:
            if 0 <= pid < len(self.data):
                out.append((pid, self.data[pid]))
        if out:
            return out
        # (b) 语料字面匹配(偏好聚焦的较短段)
        hits = [(i, s) for i, s in enumerate(self.data) if minlen <= len(s) <= maxlen and ent in s]
        if hits:
            hits.sort(key=lambda x: len(x[1]))
            return hits[:n]
        # (c) dense 兜底
        res = []
        for d, _ in self.faiss.GetTopK(ent, n + 2):
            s = d.page_content.strip()
            if len(s) >= minlen:
                pid = (d.metadata or {}).get("id")
                res.append((pid if pid is not None else self.content2id.get(s, -1), s))
            if len(res) >= n:
                break
        return res

    def _add(self, order, seen, pairs, k):
        for pid, txt in pairs:
            if pid in seen:
                continue
            seen.add(pid); order.append((pid, txt))
            if len(order) >= k:
                return True
        return False

    def retrieve(self, query, k=10):
        seeds = self.link(query)
        if not seeds:
            return [((d.metadata or {}).get("id"), d.page_content.strip())
                    for d, _ in self.faiss.GetTopK(query, k)]
        order, seen = [], set()
        if self.asks_disease(query):
            # 跨源/多跳: 取 seed 的疾病邻居(桥接实体), 返回其来源段
            nbrs = self.neighbors(seeds, ttype="疾病") or self.neighbors(seeds)
            for nb in nbrs:
                if self._add(order, seen, self._passages_for(nb, 2), k):
                    return order
            # 多跳第二跳: 桥接疾病的表现/治疗邻居(若问到表现/护理)
            if re.search(r"表现|症状|护理|治疗", query):
                for nb in nbrs[:4]:
                    sym = self.neighbors([nb], ttype="症状与体征", cap=3)
                    for s in sym:
                        if self._add(order, seen, self._passages_for(s, 1), k):
                            return order
            # 补 seed 自身
            for s in seeds:
                if self._add(order, seen, self._passages_for(s, 2), k):
                    return order
        else:
            # 聚合: 以 seed 自身的来源段为主(含集中描述段)
            for s in seeds:
                if self._add(order, seen, self._passages_for(s, 4), k):
                    return order
            # 再补相关邻居(症状/治疗)的来源段
            it_rels = {"表现为"} if re.search(r"表现|症状|体征", query) else None
            it_ttype = "症状与体征" if re.search(r"表现|症状|体征", query) else None
            for nb in self.neighbors(seeds, ttype=it_ttype, rels=it_rels):
                if self._add(order, seen, self._passages_for(nb, 1), k):
                    return order
        return order[:k]
