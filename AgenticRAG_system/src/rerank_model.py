from transformers import AutoModelForSequenceClassification, AutoTokenizer
import os
import torch

from bm25_retriever import BM25
from config import *

os.environ["TOKENIZERS_PARALLELISM"] = "false"

DEVICE = LLM_DEVICE
DEVICE_ID = "0"
CUDA_DEVICE = f"{DEVICE}:{DEVICE_ID}" if DEVICE_ID else DEVICE


# 释放未使用的GPU缓存
def torch_gc():
    if torch.cuda.is_available():
        with torch.cuda.device(CUDA_DEVICE):
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


# 加载重排序模型
class reRankLLM(object):
    def __init__(self, model_path, max_length = 512):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.eval()
        requested_device = os.environ.get("RERANK_DEVICE", "").strip().lower()
        self.device = torch.device(
            "cpu" if requested_device == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cuda":
            self.model.half()
        self.model.to(self.device)
        self.max_length = max_length
        default_batch_size = 8 if self.device.type == "cuda" else 2
        self.batch_size = int(os.environ.get("RERANK_BATCH_SIZE", default_batch_size))

    # 计算查询与文档的相关性并按得分降序排列
    def predict(self, query, docs):
        pairs = [(query, doc.page_content) for doc in docs]
        scores = []
        for start in range(0, len(pairs), self.batch_size):
            batch_pairs = pairs[start:start + self.batch_size]
            inputs = self.tokenizer(batch_pairs, padding=True, truncation=True, return_tensors='pt', max_length=self.max_length).to(self.device)
            with torch.no_grad():
                batch_scores = self.model(**inputs).logits
            scores.extend(batch_scores.detach().cpu().reshape(-1).tolist())
            del inputs, batch_scores
        response = [doc for score, doc in sorted(zip(scores, docs), reverse=True, key=lambda x:x[0])]
        torch_gc()
        return response
