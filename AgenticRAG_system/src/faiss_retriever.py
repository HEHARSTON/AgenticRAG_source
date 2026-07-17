#!/usr/bin/env python
# coding: utf-8


from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import torch


class FaissRetriever(object):
    # 初始化文档块索引
    def __init__(self, model_path, data):
        self.embeddings  = HuggingFaceEmbeddings(
                               model_name = model_path,
                               model_kwargs = {"device":"cuda"},
                               encode_kwargs = {"batch_size": 64}
                           )
        docs = []
        for idx, line in enumerate(data):
            line = line.strip("\n").strip()
            docs.append(Document(page_content=line, metadata={"id": idx}))
        self.vector_store = FAISS.load_local("./faiss_index", self.embeddings, allow_dangerous_deserialization=True)
        del self.embeddings
        torch.cuda.empty_cache()

    # 获取Top-K文档块
    def GetTopK(self, query, k):
       context = self.vector_store.similarity_search_with_score(query, k=k)
       return context

    # 返回FAISS检索对象
    def GetvectorStore(self):
        return self.vector_store
