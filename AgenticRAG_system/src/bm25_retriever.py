#!/usr/bin/env python
# coding: utf-8

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
import jieba


class BM25(object):
    # 遍历文档，首先做分词，然后把分词后的文档和全文文档建立索引和映射关系
    def __init__(self, documents):
        docs = []
        full_docs = []
        for idx, line in enumerate(documents):
            line = line.strip("\n").strip()
            if len(line) < 5:
                continue
            tokens = " ".join(jieba.cut_for_search(line))
            docs.append(Document(page_content=tokens, metadata={"id": idx}))

            words = line.split("\t")
            full_docs.append(Document(page_content=words[0], metadata={"id": idx}))

        self.documents = docs
        self.full_documents = full_docs
        # 按原始行号(passage_id)映射到全文,避免用原始 id 去索引被压缩过的列表
        self.full_by_id = {d.metadata["id"]: d for d in full_docs}
        self.retriever = self._init_bm25()

    # 初始化BM25的知识库
    def _init_bm25(self):
        return BM25Retriever.from_documents(self.documents)

    # 获得得分在topk的文档和分数
    def GetBM25TopK(self, query, topk):
        self.retriever.k = topk
        query = " ".join(jieba.cut_for_search(query))
        ans_docs = self.retriever.invoke(query)
        ans = []
        for line in ans_docs:
            doc_id = line.metadata["id"]
            # 使用原始段落编号映射全文
            full = self.full_by_id.get(doc_id)
            if full is not None:
                ans.append(full)
            else:
                print(f"Invalid index: {doc_id} not in full_by_id")
        return ans
