# -*- coding: utf-8 -*-
"""Graph retrieval for the Agentic-RAG debriefing workflow.

Queries are linked to seed entities. Source passages are then taken from
those entities and their neighbors. Eligible relational queries receive one
additional hop when the required links are present.
"""
import collections
import json
import os
from pathlib import Path
import re

from nekg_schema import (
    ENTITY_TYPES,
    RELATIONS,
    canonicalize_entity_type,
    canonicalize_relation,
)

RELATIONAL_CUES = (
    "风险", "危险因素", "导致", "引起", "有关", "相关", "并发症", "表现", "症状",
    "体征", "护理", "措施", "机制", "路径", "为什么", "如何", "优先", "评估",
    "诊断", "治疗", "禁忌", "依据", "联系", "区别", "分类", "包括", "预防",
)
STOP = {
    "临床表现", "症状", "体征", "表现", "疾病", "感染", "并发症", "治疗", "护理",
    "检查", "指标", "病因", "危险因素", "药物", "炎症", "健康教育", "名词解释",
    "评估", "措施", "诊断", "综合征", "因素", "感染病",
}


class GraphRAG(object):
    def __init__(self, graph_path, faiss, data, provenance_path=None):
        graph = json.load(open(graph_path, encoding="utf-8"))
        self.typ = {}
        for node in graph.get("nodes", []):
            name = (node.get("name") or "").strip()
            if len(name) < 2:
                continue
            entity_type = canonicalize_entity_type(node.get("type_zh") or node.get("type") or "")
            if entity_type in ENTITY_TYPES:
                self.typ[name] = entity_type
        self.out = collections.defaultdict(list)
        self.incoming = collections.defaultdict(list)
        for edge in graph.get("edges", []):
            relation = canonicalize_relation(edge.get("rel_zh") or edge.get("rel") or "")
            source = (edge.get("source") or "").strip()
            target = (edge.get("target") or "").strip()
            if relation not in RELATIONS or not source or not target or source == target:
                continue
            self.out[source].append((relation, target))
            self.incoming[target].append((relation, source))
        self.names = sorted(self.typ, key=len, reverse=True)
        self.faiss = faiss
        self.data = [ln.strip("\n").strip() for ln in data]
        self.content2id = {text: index for index, text in enumerate(self.data)}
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
            if name in STOP or self.typ.get(name) not in ENTITY_TYPES:
                continue
            if name in query and not any(name in earlier for earlier in used):
                seeds.append(name)
                used.append(name)
            if len(seeds) >= max_seeds:
                break
        return seeds

    def _neighbors(self, entity, cap=8):
        found = []
        for pool in (self.out.get(entity, []), self.incoming.get(entity, [])):
            for relation, other in pool:
                if relation not in RELATIONS or other in STOP or other == entity:
                    continue
                if other not in found:
                    found.append(other)
                if len(found) >= cap:
                    return found
        return found

    def neighbors(self, seeds, ttype=None, rels=None, cap=10):
        entities = []
        allowed_relations = set(rels) if rels else set(RELATIONS)
        for seed in seeds:
            for relation, other in self.out.get(seed, []):
                if relation not in allowed_relations:
                    continue
                if ttype and self.typ.get(other) != ttype:
                    continue
                if other not in entities and other not in seeds and other not in STOP:
                    entities.append(other)
            if len(entities) >= cap:
                break
        return entities[:cap]

    def _passages_for(self, entity, n=2, minlen=20, maxlen=600):
        passages = []
        for pid in self.prov.get(entity, [])[:n]:
            if isinstance(pid, int) and 0 <= pid < len(self.data):
                passages.append((pid, self.data[pid]))
        if passages:
            return passages
        hits = [
            (index, text)
            for index, text in enumerate(self.data)
            if minlen <= len(text) <= maxlen and entity in text
        ]
        if hits:
            hits.sort(key=lambda item: len(item[1]))
            return hits[:n]
        if self.faiss is None:
            return []
        dense = []
        for document, _score in self.faiss.GetTopK(entity, n + 2):
            text = document.page_content.strip()
            if len(text) < minlen:
                continue
            pid = (document.metadata or {}).get("id")
            dense.append((pid if pid is not None else self.content2id.get(text, -1), text))
            if len(dense) >= n:
                break
        return dense

    def _add(self, order, seen, pairs, k):
        for pid, text in pairs:
            if pid in seen or not text:
                continue
            seen.add(pid)
            order.append((pid, text))
            if len(order) >= k:
                return True
        return False

    @staticmethod
    def _relational(query):
        return sum(1 for cue in RELATIONAL_CUES if cue in query) >= 1

    def retrieve(self, query, k=10):
        seeds = self.link(query)
        if not seeds:
            return []
        order, seen, selected = [], set(), list(seeds)
        for seed in seeds:
            if self._add(order, seen, self._passages_for(seed, 2), k):
                return order[:k]
        first_hop = []
        for seed in seeds:
            for other in self._neighbors(seed):
                if other not in selected:
                    first_hop.append(other)
                    selected.append(other)
                if len(first_hop) >= 8:
                    break
        for entity in first_hop:
            if self._add(order, seen, self._passages_for(entity, 2), k):
                return order[:k]
        if self._relational(query):
            second_hop = []
            for entity in first_hop:
                for other in self._neighbors(entity, cap=4):
                    if other not in selected:
                        second_hop.append(other)
                        selected.append(other)
                    if len(second_hop) >= 8:
                        break
            for entity in second_hop:
                if self._add(order, seen, self._passages_for(entity, 1), k):
                    return order[:k]
        return order[:k]
