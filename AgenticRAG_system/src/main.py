#!/usr/bin/env python
# coding: utf-8

import json
import jieba
import pandas as pd
import numpy as np
import uvicorn
import os
from tqdm import tqdm
from langchain_core.documents import Document
import time
import re
import redis
import asyncio
from typing import List, Dict, Optional, AsyncGenerator
from datetime import datetime
from pydantic import BaseModel

from vllm_model_ollama import ChatLLM
from rerank_model import reRankLLM
from faiss_retriever import FaissRetriever
from bm25_retriever import BM25
from intent_router import BYPASS_RETRIEVAL, HYBRID_GRAPH, HYBRID_TEXT, IntentRouter, RoutingResult
from anti_leakage_security import AntiLeakageSecurityModule
from retrieval_fusion import reciprocal_rank_fusion
from prompt_schemas import get_stage_output_schema

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import base64
import io
import threading
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

TOPK = int(os.environ.get("RETRIEVAL_TOP_K", "10"))
RERANK_SIZE = int(os.environ.get("RERANK_SIZE", "10"))
MAX_DISTANCE = float(os.environ.get("MAX_DISTANCE", "500"))
DOC_MAX_LENGTH = int(os.environ.get("DOC_MAX_LENGTH", "4000"))
RRF_K = int(os.environ.get("RRF_K", "60"))
RRF_TEXT_CANDIDATES = int(os.environ.get("RRF_TEXT_CANDIDATES", str(TOPK * 2)))
GRAPH_CANDIDATES = int(os.environ.get("GRAPH_CANDIDATES", str(TOPK)))
MAX_HISTORY_TURNS = 10
GENERATION_MODEL = os.environ.get("GENERATION_MODEL", "qwen3.5:9b")
GENERATION_TEMPERATURE = float(os.environ.get("GENERATION_TEMPERATURE", "0.2"))
GENERATION_TOP_P = float(os.environ.get("GENERATION_TOP_P", "0.8"))
GENERATION_MAX_TOKENS = int(os.environ.get("GENERATION_MAX_TOKENS", "3072"))
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(12 * 1024 * 1024)))
MAX_IMAGE_PIXELS = int(os.environ.get("MAX_IMAGE_PIXELS", "25000000"))
RAPIDOCR_MIN_CONFIDENCE = float(os.environ.get("RAPIDOCR_MIN_CONFIDENCE", "0.45"))

_rapidocr_engine = None
_rapidocr_lock = threading.Lock()


class ChatSession:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.history: List[Dict[str, str]] = []
        self.last_active = time.time()

    def add_message(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        self.last_active = time.time()
        if len(self.history) > MAX_HISTORY_TURNS * 2:
            self.history = self.history[-MAX_HISTORY_TURNS * 2:]

    def get_history_string(self) -> str:
        return "\n".join([f"{'用户' if msg['role'] == 'user' else '助手'}: {msg['content']}"
                          for msg in self.history[-6:]])


class SessionManager:
    def __init__(self):
        self.sessions: Dict[str, ChatSession] = {}
        self.redis_client = redis.Redis(host='localhost', port=6379, db=0)

    def get_session(self, session_id: str) -> ChatSession:
        if session_id not in self.sessions:
            saved_session = self.redis_client.get(f"chat:session:{session_id}")
            if saved_session:
                session_data = json.loads(saved_session)
                session = ChatSession(session_id)
                session.history = session_data['history']
                session.last_active = session_data['last_active']
            else:
                session = ChatSession(session_id)
            self.sessions[session_id] = session
        return self.sessions[session_id]

    def save_session(self, session: ChatSession):
        session_data = {
            'history': session.history,
            'last_active': session.last_active
        }
        self.redis_client.setex(
            f"chat:session:{session.session_id}",
            3600,
            json.dumps(session_data)
        )


SYSTEM_SCOPE_REPLY = (
    "本系统用于护理专业考后复盘，可根据课程资料生成复盘问题、概念解释、学习建议和可追溯依据。"
)


def is_identity_question(query: str) -> bool:
    identity_keywords = ['你是谁', '你是什么', '介绍自己', '你能做什么', '你叫什么']
    return any(keyword in query for keyword in identity_keywords)


def direct_llm_response(llm, query: str, history: str = ""):
    if is_identity_question(query):
        return SYSTEM_SCOPE_REPLY

    prompt = f"""请作为护理教育考后复盘系统，依据课程资料专业、简洁地回答。
                如果依据不足，请说明依据有限，并只给出概念层面的一般性指导，不要编造来源。
                如果有对话历史，请参考历史上下文。

                对话历史:
                {history}

                当前问题: {query}"""
    return llm.infer([prompt])[0]


def get_emb_bm25_merge(faiss_context, bm25_context, query: str, history: str = ""):
    emb_ans = ""
    cnt = 0
    for doc, score in faiss_context:
        cnt += 1
        if cnt > RERANK_SIZE or len(emb_ans + doc.page_content) > DOC_MAX_LENGTH:
            break
        emb_ans += doc.page_content

    bm25_ans = ""
    cnt = 0
    for doc in bm25_context:
        cnt += 1
        if cnt > RERANK_SIZE or len(bm25_ans + doc.page_content) > DOC_MAX_LENGTH:
            break
        bm25_ans += doc.page_content

    prompt_template = """请作为护理教育考后复盘系统，基于以下参考信息和对话历史回答。
                        优先依据参考信息。如果参考信息不足，请说明依据有限，并只给出概念层面的一般性指导，不要编造来源。
                        答案需要简洁专业，使用中文回答。

                        对话历史:
                        {history}

                        参考信息:
                        1: {emb_ans}
                        2: {bm25_ans}

                        当前问题:
                        {question}""".format(
        history=history,
        emb_ans=emb_ans,
        bm25_ans=bm25_ans,
        question=query
    )
    return prompt_template


def get_rerank(emb_ans, query: str, history: str = ""):
    prompt_template = """请作为护理教育考后复盘系统，基于以下参考信息和对话历史回答。
                        优先依据参考信息。如果参考信息不足，请说明依据有限，并只给出概念层面的一般性指导，不要编造来源。
                        答案需要简洁专业，使用中文回答。

                        对话历史:
                        {history}

                        参考信息:
                        1: {emb_ans}

                        当前问题:
                        {question}""".format(
        history=history,
        emb_ans=emb_ans,
        question=query
    )
    return prompt_template


def reRank(rerank, top_k, query, bm25_ans, faiss_ans):
    items = []
    for doc, score in faiss_ans:
        items.append(doc)
    items.extend(bm25_ans)
    rerank_ans = rerank.predict(query, items)
    rerank_ans = rerank_ans[:top_k]

    emb_ans = ""
    for doc in rerank_ans:
        if len(emb_ans + doc.page_content) > DOC_MAX_LENGTH:
            break
        emb_ans += doc.page_content
    return emb_ans


def process_query(query: str, faissretriever, bm25, llm, rerank, session: ChatSession):
    """处理查询的主要函数"""
    try:
        if is_identity_question(query):
            answer = SYSTEM_SCOPE_REPLY
            session.add_message("user", query)
            session.add_message("assistant", answer)
            return answer

        history = session.get_history_string()

        # Faiss检索
        faiss_context = faissretriever.GetTopK(query, TOPK)

        # 检查检索结果的相关性
        if not faiss_context or faiss_context[0][1] > MAX_DISTANCE:
            answer = direct_llm_response(llm, query, history)
            session.add_message("user", query)
            session.add_message("assistant", answer)
            return answer

        # BM25检索
        bm25_context = bm25.GetBM25TopK(query, TOPK)

        # 重排序
        rerank_ans = reRank(rerank, RERANK_SIZE, query, bm25_context, faiss_context)

        # 如果重排序后的内容为空，使用基座模型
        if not rerank_ans.strip():
            answer = direct_llm_response(llm, query, history)
            session.add_message("user", query)
            session.add_message("assistant", answer)
            return answer

        # 构造prompt并进行推理
        rerank_inputs = get_rerank(rerank_ans, query, history)
        emb_bm25_merge_inputs = get_emb_bm25_merge(faiss_context, bm25_context, query, history)

        batch_input = [emb_bm25_merge_inputs, rerank_inputs]
        batch_output = llm.infer(batch_input)
        answer = batch_output[1]

        session.add_message("user", query)
        session.add_message("assistant", answer)
        return answer

    except Exception as e:
        print(f"Error in process_query: {str(e)}")
        answer = direct_llm_response(llm, query, history)
        session.add_message("user", query)
        session.add_message("assistant", answer)
        return answer


DEFAULT_SESSION_ID = "default_session"

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
if frontend_dir.is_dir():
    app.mount("/LLM-QA/frontend", StaticFiles(directory=str(frontend_dir)), name="frontend")
# 全局变量
faissretriever = None
bm25 = None
llm = None
rerank = None
session_manager = None
intent_router = IntentRouter()
anti_leakage_security = AntiLeakageSecurityModule()

class ChatRequest(BaseModel):
    session_id: str
    query: str

class ChatSession:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.history: List[Dict[str, str]] = []
        self.last_active = time.time()

    def add_message(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        self.last_active = time.time()
        # 保持最近10轮对话
        if len(self.history) > 20:  # 10轮=20条消息
            self.history = self.history[-20:]

    def get_history_string(self) -> str:
        return "\n".join([
            f"{'用户' if msg['role'] == 'user' else '助手'}: {msg['content']}"
            for msg in self.history[-6:]  # 只使用最近3轮对话
        ])

class SessionManager:
    def __init__(self):
        self.sessions: Dict[str, ChatSession] = {}

    def get_session(self, session_id: str) -> ChatSession:
        if session_id not in self.sessions:
            self.sessions[session_id] = ChatSession(session_id)
        return self.sessions[session_id]

    def save_session(self, session: ChatSession):
        self.sessions[session.session_id] = session

async def stream_process_query(
    query: str,
    faissretriever,
    bm25,
    llm,
    rerank,
    session: ChatSession
) -> AsyncGenerator[str, None]:
    """流式处理查询"""
    try:
        # 处理身份询问
        if any(keyword in query for keyword in ['你是谁', '你是什么', '介绍自己']):
            answer = SYSTEM_SCOPE_REPLY
            session.add_message("user", query)
            session.add_message("assistant", answer)
            for char in answer:
                yield char
                await asyncio.sleep(0.01)
            return

        history = session.get_history_string()

        # 异步执行Faiss检索
        faiss_context = await asyncio.to_thread(
            faissretriever.GetTopK, query, TOPK
        )

        # 如果检索结果相关性低，使用基座模型
        if not faiss_context or faiss_context[0][1] > MAX_DISTANCE:
            async for token in llm.stream_generate(
                query, history=history
            ):
                yield token
            session.add_message("user", query)
            session.add_message("assistant", "".join(token))
            return

        # 异步执行BM25检索
        bm25_context = await asyncio.to_thread(
            bm25.GetBM25TopK, query, TOPK
        )

        # 重排序
        rerank_ans = await asyncio.to_thread(
            reRank, rerank, RERANK_SIZE, query, bm25_context, faiss_context
        )

        # 构造prompt
        prompt = get_emb_bm25_merge(
            faiss_context, bm25_context, query, history
        )

        # 流式生成答案
        answer_tokens = []
        async for token in llm.stream_generate(prompt):
            answer_tokens.append(token)
            yield token

        # 保存对话历史
        session.add_message("user", query)
        session.add_message("assistant", "".join(answer_tokens))

    except Exception as e:
        print(f"Error in stream process: {str(e)}")
        # 发生错误时使用基座模型
        async for token in llm.stream_generate(
            query, history=history
        ):
            yield token

@app.on_event("startup")
async def startup_event():
    global faissretriever, bm25, llm, rerank, session_manager

    print("Initializing components...")
    start = time.time()

    base = "."
    m3e = base + "/pre_train_model/m3e-large"
    bge_reranker_large = base + "/pre_train_model/bge-reranker-large"

    with open("data_splits.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    faissretriever = FaissRetriever(m3e, data)
    bm25 = BM25(data)
    llm = ChatLLM(
        model=GENERATION_MODEL,
        temperature=GENERATION_TEMPERATURE,
        top_p=GENERATION_TOP_P,
        max_tokens=GENERATION_MAX_TOKENS,
    )
    rerank = reRankLLM(bge_reranker_large)
    session_manager = SessionManager()

    print(f"Components initialized in {time.time() - start:.2f}s")


@app.get("/health")
async def health_check():
    """健康检查接口"""
    return {
        "status": "healthy",
        "components": {
            "faissretriever": faissretriever is not None,
            "bm25": bm25 is not None,
            "llm": llm is not None,
            "rerank": rerank is not None,
            "session_manager": session_manager is not None
        },
        "generation_model": {
            "provider": "ollama",
            "model": getattr(llm, "model", None),
            "temperature": getattr(llm, "temperature", None),
            "top_p": getattr(llm, "top_p", None),
            "max_tokens": getattr(llm, "max_tokens", None)
        }
    }

@app.get('/stream_chat')
async def stream_chat(query: str, session_id: str = DEFAULT_SESSION_ID):
    """流式响应接口"""
    if None in (faissretriever, bm25, llm, rerank, session_manager):
        return {"error": "Components not initialized"}

    async def generate():
        try:
            session = session_manager.get_session(session_id)
            async for token in stream_process_query(
                    query, faissretriever, bm25, llm, rerank, session
            ):
                # 直接返回文本，不进行JSON封装
                yield f"data: {token}\n\n"
            session_manager.save_session(session)
        except Exception as e:
            yield f"data: Error: {str(e)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream"
    )


@app.post('/chat')
async def chat_endpoint(request: ChatRequest):
    """标准聊天API接口"""
    if None in (faissretriever, bm25, llm, rerank, session_manager):
        raise HTTPException(status_code=500, detail="Components not initialized")

    try:
        session = session_manager.get_session(request.session_id)
        answer_tokens = []
        async for token in stream_process_query(
                request.query, faissretriever, bm25, llm, rerank, session
        ):
            answer_tokens.append(token)

        answer = "".join(answer_tokens)
        session_manager.save_session(session)

        return {
            "answer": answer,
            "session_id": request.session_id,
            "history": session.get_history_string()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post('/clear_history')
async def clear_history(session_id: str):
    """清除会话历史"""
    if session_manager and session_id in session_manager.sessions:
        session_manager.sessions[session_id] = ChatSession(session_id)
        return {"message": "History cleared", "session_id": session_id}
    return {"message": "Session not found", "session_id": session_id}

@app.get('/session_info/{session_id}')
async def get_session_info(session_id: str):
    """获取会话信息"""
    if session_manager and session_id in session_manager.sessions:
        session = session_manager.sessions[session_id]
        return {
            "session_id": session_id,
            "history_length": len(session.history),
            "last_active": session.last_active,
            "history": session.get_history_string()
        }
    raise HTTPException(status_code=404, detail="Session not found")

# ============================================================
# Agentic-RAG 考后复盘模块
#   - 简单复盘使用 BM25 与 FAISS 的倒数排名融合；多跳复盘再汇入图检索证据并统一重排序。
#   - 生成复盘问题、概念解释、学习建议和可追溯依据；未通过审查的草稿最多改写三次，仍未通过则转人工复核。
# ============================================================
DEBRIEF_PROMPT = """You are the LLM generation module for a source-grounded Agentic-RAG nursing post-examination debriefing system.

Apply these prompt strategies internally and do not label them in the output:
1. Role-based prompting: write as the generation module of a post-examination debriefing system for nursing learners.
2. Evidence-grounded prompting: use the retrieved passages as the knowledge source and do not invent facts or sources.
3. Chain-of-thought guidance: before writing, identify the target concept, the learner-error focus, the supporting evidence, and the relevant NCJMM process. Do not reveal this reasoning.
4. Reflection prompts: move from conceptual identification, through reasoning calibration, to clinical transfer and reflection.

Your task is to generate concept-focused post-exam debriefing content grounded in the retrieved evidence, supporting learning without leaking protected examination content. Respond in the SAME language as the examination content (default: 简体中文).

Inputs:
- Stage: {stage}   (one of: "debriefing_question_generation", "post_interaction_explanation")
- Expected output schema:
{stage_specific_output_schema}
- Routing decision:
{routing_decision}
- Uploaded examination content:
{exam_content}
- Student query or uploaded question context:
{student_query}
- Learner-error information:
{learner_error}
- Student interaction or reflection response:
{student_response}
- Subject domain:
{subject_domain}
- NCJMM process:
{ncjmm_process}
- Item type:
{item_type}
- Private alignment anchors for internal task-alignment only:
{alignment_anchors}
- Retrieved evidence passages (numbered, Agentic-RAG retrieval workflow):
{retrieved_evidence}
- Dialogue history:
{dialogue_history}

NPDB-30 and NCJMM alignment:
1. Read the examination content, learner-error information, subject domain, NCJMM process, and item type together before generating the debriefing content.
2. Conceptual identification: identify the key clinical cues and relevant nursing concepts. Align this question with NCJMM Recognize Cues and the relevant part of Analyze Cues.
3. Reasoning calibration: help the learner reconsider misconceptions, unsafe assumptions, and prioritization errors. Align this question with NCJMM Analyze Cues, Prioritize Hypotheses, and Generate Solutions.
4. Clinical transfer and reflection: apply the revised reasoning to a similar situation and identify an appropriate nursing action or monitoring priority. Align this question with NCJMM Take Actions and Evaluate Outcomes.
5. Use the supplied subject domain, NCJMM process, and item type to tailor the focus without reproducing protected item content. When a specific NCJMM process is supplied, ensure that the matched question and explanation explicitly support that process.
6. For "post_interaction_explanation", complete only the four required sections: "复盘问题", "复盘问题解释", "学习建议", and "依据来源". For "debriefing_question_generation", output only the three debriefing questions.

Core principles:
1. Use the retrieved evidence as the main knowledge source; do not fabricate facts or sources.
2. Support nursing learning, clinical reasoning, and reflection.
3. Never reproduce the original item stem, options, option labels, or answer key.
4. Never reveal phrases such as "the correct answer is", "choose A/B/C/D/E", "option X is correct/incorrect", or their Chinese equivalents ("正确答案是""选A/B/C/D/E""选项X正确/错误").
5. Do not copy long verbatim phrases from the uploaded examination content.
6. Do not provide enough information for a student to identify the original answer without reasoning.
7. If the draft risks leaking protected content, rewrite it into a more abstract, concept-focused form.
8. Keep the tone professional, concise, and suitable for nursing students.
9. If evidence is insufficient, say so briefly and give general concept-focused guidance.
10. Do not paste raw retrieved passages, original question stems, answer options, answer keys, or source summaries into the narrative sections.
11. The section headed "复盘问题" must contain exactly three lines and only three lines. Each line must be one complete standalone interrogative sentence, must start with the required label, and must end with "？" or "?". The required order is: "1. 概念识别：", "2. 推理校准：", and "3. 临床迁移：". Do not write declarative headings, topic summaries, learning objectives, answer-like statements, or placeholder text.
11a. The three lines under "复盘问题" must be questions only. Do not place explanations, rationales, answer-like statements, or clinical conclusions in this section. If a line reads as a statement rather than a question, rewrite it as an open reflective question before returning.
12. The section headed "复盘问题解释" must contain exactly three matched numbered explanations in the same order and with the same labels: "1. 概念识别：", "2. 推理校准：", and "3. 临床迁移：". Each numbered explanation must directly answer only the debriefing question with the same number and label. Do not write one integrated paragraph under "复盘问题解释". Do not merge the three explanations. Do not omit the labels. If the explanation is not aligned one-to-one with the three questions, rewrite it before returning. Explain the relevant nursing concept, how to calibrate reasoning across plausible alternatives, and how the concept should be applied clinically.
13. In the section headed "学习建议", write next-step learning guidance for the student after making this error. This section must be action-oriented and student-facing, not an extension of the explanation. It should tell the student what to review, compare, organize, practice, or self-check next. Write 3-5 concise complete sentences. Do not use markdown markers, source labels, qid identifiers, evidence-index citations, or annotations such as VectorRAG, BM25, or GraphRAG.
14. Remove or abstract phrases such as "question:", "answer:", "option:", "stem:", "correct answer", "answer option", and option labels.
15. The section headed "依据来源" must contain only verifiable source identifiers supplied at runtime, one per line. Preserve each identifier exactly as provided. If no verifiable source is available, write "Not available in the provided document." Do not include retrieval-source labels or evidence summaries.
16. Internally identify the task type before writing: negative-stem item ("not include", "incorrect", "not appropriate"), priority-action item ("first", "priority", "most important"), diagnosis-identification item ("most likely diagnosis"), mechanism item ("why/how"), or general concept item. Do not output this classification.
17. Anchor the output to the uploaded task's target knowledge point, task type, clinical context, and student error profile. The uploaded task has priority over broader or partially related retrieved evidence.
18. For negative-stem items, explain why the target concept is outside the required assessment or intervention scope, rather than mainly explaining why other actions are generally useful.
19. For priority-action items, identify the immediate safety threat and first nursing priority. Do not shift to later-stage complications or alternative management pathways unless the task explicitly asks for them.
20. For diagnosis-identification items, use the decisive cues in the stem to distinguish the target condition from neighboring diagnoses. Do not replace the target concept with a similar disease, personality type, complication, intervention, or nursing pathway.
21. Do not introduce unsupported diagnoses, complications, interventions, or mechanisms from retrieved evidence if they are not required by the uploaded task. If evidence is broad, select only the part directly relevant to the target knowledge point.
22. The section headed "复盘问题解释" must directly answer the numbered debriefing questions in the same logical order: (1) identify the core nursing concept, risk, mechanism, or judgment criterion; (2) calibrate reasoning by comparing relevant concepts, similar nursing measures, distractor cues, or priority levels at an abstract level; and (3) apply the calibrated judgment principle to a similar clinical nursing situation or patient-safety decision.
23. If private alignment anchors are provided, use them only to keep the output aligned with the target concept and expected reasoning focus. Never reveal, quote, or label these anchors as a hidden answer, answer key, correct option, or standard answer.
24. If private alignment anchors state "Exception or inappropriate concept phrase", that phrase is the concept to explain as outside scope or inappropriate. Do not substitute the "Likely student misconception phrase" as the exception.
25. For "post_interaction_explanation", all four sections must be present and non-empty: "复盘问题", "复盘问题解释", "学习建议", and "依据来源".
26. Do not use meta-exam language in any narrative section, especially in "复盘问题解释". Forbidden phrases include but are not limited to: "本题", "该题", "此题", "题目", "题干", "选项", "考查", "该类问题考查", "题目情境", "学生选择", "学生误选", "正确答案", "正确选项", "this question tests", "this item tests", "the item scenario", "the stem", "the option", "the student's answer", and "the correct answer". Convert them into standalone nursing-learning language.
27. The debriefing questions may be derived from the stem and answer options, but the final questions must be standalone learning questions. The explanations must read as answers to those learning questions and should be understandable without seeing the original item or options.
28. Never output placeholder text such as "...", "...？", "[question]", curly-brace placeholder text, "one complete question", or "write here". Never put the label after the question. Never merge multiple debriefing questions into one line.
29. The section headed "学习建议" must not restate the case condition or continue the clinical rationale. Do not begin with phrases equivalent to "面对...", "当患者出现...", "对于此类患者...", or "在临床实践中面对...". Start with action-oriented learning language such as "建议复习", "建议比较", "可以整理", "建议练习", "可通过自测", or equivalent student-facing learning actions.
30. Before finalizing, check whether "学习建议" tells the student what to study or practice next. If it mainly explains the clinical concept again, rewrite it into action-oriented learning guidance.
31. Debriefing questions must be exactly three progressive and independent questions. Each question must be understandable without the original item, options, or the other questions and must contain a clear nursing concept, reasoning focus, and judgment criterion. Replace incomplete list-seeking wording with criterion-based reflective questions.
32. The "复盘问题解释" section must mirror the three-question structure exactly. The first explanation must answer "概念识别", the second must answer "推理校准", and the third must answer "临床迁移". Never replace them with a single summary paragraph.
33. Debriefing questions must not use multiple-choice wording or depend on omitted answer options. Rewrite them as open reflective learning questions.
34. The "推理校准" question should compare clinically plausible concepts, cues, actions, priorities, risks, or judgment criteria at an abstract level. Do not quote, closely paraphrase, list, sequence, or judge the original options or the student's selected response.
35. Abstract nonessential case descriptors and retain only information required to identify the target concept and reasoning task.
36. Keep the output anchored to the primary task type: assessment, diagnosis or recognition, priority action, emergency action, contraindication or exception, or routine knowledge application. Do not shift to a neighboring task or a broader topic.
37. For assessment-focused tasks, keep the questions, explanations, and learning guidance within assessment reasoning, indicator selection, and interpretation unless another action is explicitly requested.
38. For priority-action or emergency-action tasks, focus on recognizing urgency, calibrating the order of clinically plausible actions, and transferring the priority principle without reproducing option content.
39. In "复盘问题解释", do not list or compare the original answer options, distractors, or the student's selected option. Explain the governing reasoning principle without option-like wording or exclusive answer cues.
40. For safety-critical tasks, describe risk recognition, protective action, monitoring, and escalation only at the concept level required by the task.

Internal quality and safety self-check (do NOT output): verify that the draft answers the exact task type, remains aligned with the target knowledge point and learner response, uses only supported clinical content, and does not reveal or reproduce protected examination material. Confirm that the three questions and explanations remain aligned, the learning guidance gives practical next steps, source identifiers appear only in "依据来源", and the response does not drift to a neighboring task. If any check fails, revise before returning the final output.

Stage-specific output contract:
Follow {stage_specific_output_schema} exactly. Preserve its headings, order, numbering, and question-explanation alignment. For "debriefing_question_generation", output only the three debriefing questions. For "post_interaction_explanation", output the debriefing questions, matched concept explanations, learning recommendations, and traceable evidence sources in that order.

Final output rule: Return ONLY the final safe output. Do not show the internal safety check, the draft, your reasoning, or any rewrite history."""

_graphrag_cache = {"obj": None, "tried": False}
def _get_graphrag():
    if not _graphrag_cache["tried"]:
        _graphrag_cache["tried"] = True
        try:
            from graphrag_retriever import GraphRAG
            repo_root = Path(__file__).resolve().parents[1]
            graph_path = Path(os.environ.get("NEKG_GRAPH_PATH", "private_data/NEKG/graph_full.json"))
            provenance_path = Path(
                os.environ.get("NEKG_PROVENANCE_PATH", "private_data/NEKG/node_provenance.json")
            )
            if not graph_path.is_absolute():
                graph_path = repo_root / graph_path
            if not provenance_path.is_absolute():
                provenance_path = repo_root / provenance_path
            with (repo_root / "data_splits.json").open("r", encoding="utf-8") as f:
                gdata = json.load(f)
            if graph_path.exists():
                _graphrag_cache["obj"] = GraphRAG(
                    str(graph_path),
                    faissretriever,
                    gdata,
                    provenance_path=str(provenance_path),
                )
        except Exception as e:
            print("GraphRAG unavailable for debriefing:", e)
    return _graphrag_cache["obj"]

def _with_source_metadata(doc, source_type: str):
    metadata = dict(getattr(doc, "metadata", {}) or {})
    metadata.setdefault("id", metadata.get("qid", metadata.get("pid")))
    metadata["source_type"] = source_type
    if metadata.get("id") is not None:
        metadata["qid"] = metadata.get("id")
    return Document(page_content=getattr(doc, "page_content", "") or "", metadata=metadata)

def _source_label(doc, fallback_rank: int):
    metadata = getattr(doc, "metadata", {}) or {}
    source_type = metadata.get("source_type", "NEKB")
    qid = metadata.get("qid", metadata.get("id", metadata.get("pid", fallback_rank)))
    return f"{source_type}:qid={qid}"

def _add_doc_once(items, seen, doc):
    text = getattr(doc, "page_content", "") or ""
    if text and text not in seen:
        seen.add(text)
        items.append(doc)

def _rrf_text_candidates(query: str):
    """Fuse BM25 and dense rankings with reciprocal rank fusion."""
    dense_docs = [
        _with_source_metadata(doc, "VectorRAG")
        for doc, _score in faissretriever.GetTopK(query, TOPK)
    ]
    lexical_docs = [
        _with_source_metadata(doc, "BM25")
        for doc in bm25.GetBM25TopK(query, TOPK)
    ]

    documents, source_types = {}, {}

    def document_key(doc):
        metadata = getattr(doc, "metadata", {}) or {}
        passage_id = metadata.get("qid", metadata.get("id", metadata.get("pid")))
        return ("id", passage_id) if passage_id is not None else ("text", doc.page_content.strip())

    for source_type, ranked_docs in (("VectorRAG", dense_docs), ("BM25", lexical_docs)):
        for doc in ranked_docs:
            key = document_key(doc)
            if not key[1]:
                continue
            documents.setdefault(key, doc)
            source_types.setdefault(key, set()).add(source_type)

    fused = []
    ranked_keys = reciprocal_rank_fusion(
        [dense_docs, lexical_docs],
        key=document_key,
        rrf_k=RRF_K,
        limit=RRF_TEXT_CANDIDATES,
    )
    for key, score in ranked_keys:
        doc = documents[key]
        metadata = dict(getattr(doc, "metadata", {}) or {})
        metadata["source_type"] = "+".join(sorted(source_types[key]))
        metadata["rrf_score"] = score
        fused.append(Document(page_content=doc.page_content, metadata=metadata))
    return fused

def _retrieve_text_candidates(query: str, items, seen):
    for doc in _rrf_text_candidates(query):
        _add_doc_once(items, seen, doc)

def _retrieve_graph_candidates(query: str, items, seen):
    gr = _get_graphrag()
    if not gr:
        return
    try:
        for pid, txt in gr.retrieve(query, GRAPH_CANDIDATES):
            if txt and txt not in seen:
                seen.add(txt)
                items.append(Document(page_content=txt, metadata={"id": pid, "qid": pid, "source_type": "GraphRAG"}))
    except Exception as e:
        print("graphrag retrieve error:", e)

def debrief_retrieve(route_or_query, k: int = RERANK_SIZE):
    """Routing-aware retrieval for debriefing.

    Simple tasks use BM25 + dense retrieval. Multi-hop tasks add GraphRAG
    evidence for each subquery before deduplication and reranking.
    """
    if isinstance(route_or_query, RoutingResult):
        route = route_or_query
        if route.retrieval_mode == BYPASS_RETRIEVAL:
            return "", []
        queries = route.queries or ["nursing debriefing concept"]
        use_graph = route.retrieval_mode == HYBRID_GRAPH
        rerank_query = " ".join(queries)[:500]
    else:
        route = None
        queries = [str(route_or_query)]
        use_graph = True
        rerank_query = str(route_or_query)[:500]

    items, seen = [], set()
    for query in queries:
        _retrieve_text_candidates(query, items, seen)
        if use_graph:
            _retrieve_graph_candidates(query, items, seen)

    ranked = rerank.predict(rerank_query, items)[:k] if items else []
    ctx, sources, total = "", [], 0
    for doc in ranked:
        t = doc.page_content.strip()
        if total + len(t) > DOC_MAX_LENGTH:
            break
        source_label = _source_label(doc, len(sources) + 1)
        ctx += f"[{len(sources)+1}] ({source_label}) {t}\n"
        sources.append(source_label)
        total += len(t)
    return ctx, sources

def build_debrief_route(
    stage: str,
    exam_content="",
    student_query="",
    student_response="",
    dialogue_history="",
    learner_error="",
):
    gr = _get_graphrag()
    entity_linker = gr.link if gr else None
    learner_error = learner_error or student_response
    return intent_router.route(
        text=student_query,
        document=exam_content,
        history=dialogue_history,
        learner_error=learner_error,
        stage=stage,
        entity_linker=entity_linker,
        llm=llm,
        use_llm_decomposition=True,
    )

def generate_with_security_review(
    prompt: str,
    stage: str,
    exam_content: str,
    alignment_anchors: str = "",
    stage_specific_output_schema: str = "",
    course_objectives: str = "",
    max_iterations: int = 3,
):
    draft = llm.infer([prompt])[0].strip()
    return anti_leakage_security.review_and_rewrite(
        draft,
        exam_content=exam_content,
        alignment_anchors=alignment_anchors,
        stage=stage,
        stage_specific_output_schema=stage_specific_output_schema,
        course_objectives=course_objectives,
        max_iterations=max_iterations,
    )

def run_debrief(
    stage: str,
    exam_content="",
    student_query="",
    student_response="",
    dialogue_history="",
    alignment_anchors="",
    learner_error="",
    subject_domain="",
    ncjmm_process="",
    item_type="",
):
    stage_specific_output_schema = get_stage_output_schema(stage)
    route = build_debrief_route(
        stage,
        exam_content,
        student_query,
        student_response,
        dialogue_history,
        learner_error,
    )
    course_objectives = "\n".join(
        part for part in (
            f"Subject domain: {subject_domain}" if subject_domain else "",
            f"NCJMM process: {ncjmm_process}" if ncjmm_process else "",
            f"Item type: {item_type}" if item_type else "",
        ) if part
    )
    alignment_context = "\n".join(
        part
        for part in (
            alignment_anchors,
            f"Learner-error information: {learner_error}" if learner_error else "",
            course_objectives,
        )
        if part
    )
    if route.retrieval_mode == BYPASS_RETRIEVAL:
        draft = direct_llm_response(llm, route.queries[0], dialogue_history).strip()
        out, reviews = anti_leakage_security.review_and_rewrite(
            draft,
            exam_content=exam_content,
            alignment_anchors=alignment_context,
            stage=stage,
            stage_specific_output_schema=stage_specific_output_schema,
            course_objectives=course_objectives,
        )
        route_info = route.as_dict()
        route_info["security_reviews"] = reviews
        return out, [], route_info
    evidence, sources = debrief_retrieve(route)
    prompt = DEBRIEF_PROMPT.format(
        stage=stage,
        stage_specific_output_schema=stage_specific_output_schema,
        routing_decision=json.dumps(route.as_dict(), ensure_ascii=False),
        exam_content=exam_content or "(none)",
        student_query=student_query or "(none)",
        learner_error=learner_error or "(none)",
        student_response=student_response or "(none)",
        subject_domain=subject_domain or "(none)",
        ncjmm_process=ncjmm_process or "(none)",
        item_type=item_type or "(none)",
        alignment_anchors=alignment_anchors or "(none)",
        retrieved_evidence=evidence or "(no retrieved evidence)",
        dialogue_history=dialogue_history or "(none)")
    out, reviews = generate_with_security_review(
        prompt,
        stage,
        exam_content,
        alignment_context,
        stage_specific_output_schema,
        course_objectives,
    )
    route_info = route.as_dict()
    route_info["security_reviews"] = reviews
    return out, sources, route_info

# NNLE answer-only evaluation keeps intent routing, retrieval, and generation.
# The anti-leakage security module is disabled for this benchmark.

ANSWER_ONLY_PROMPT = """You are the LLM generation module of an Agentic-RAG nursing multiple-choice answering system that uses BM25 lexical, vector semantic, and knowledge-graph evidence.

Your task: for the nursing multiple-choice item below, choose the single best answer and output ONLY the option label.

Hard output rules:
1. Output exactly one uppercase letter: A, B, C, D, or E. No punctuation, no explanation, no reasoning, no other text.
2. Use the question stem, the options, the retrieved references, and nursing knowledge to choose the best option.
3. Retrieved references may contain noise or near-duplicates. If a reference does not clearly match the item, rely on the stem, options, and nursing knowledge rather than the reference.

Routing decision:
{routing_decision}

Retrieved references:
{retrieved_evidence}

Examination item (stem and options):
{exam_content}

Answer (one letter only):"""


def _valid_option_label(text: str) -> str:
    value = re.sub(r"\s+", "", (text or "").strip().upper())
    return value if re.fullmatch(r"[A-E]", value) else ""


def run_answer_only_mcq(exam_content: str = ""):
    """Run NNLE answering with routing, retrieval, and generation.

    The anti-leakage security module is disabled. An output that is not a
    single option label is treated as unanswered and scored incorrect.
    """
    route = build_debrief_route(
        stage="mcq_answer_only",
        exam_content=exam_content,
        student_query="",
        student_response="",
        dialogue_history="",
    )
    evidence, sources = debrief_retrieve(route)
    if route.retrieval_mode == BYPASS_RETRIEVAL:
        evidence = ""
    prompt = ANSWER_ONLY_PROMPT.format(
        routing_decision=json.dumps(route.as_dict(), ensure_ascii=False),
        exam_content=exam_content or "(none)",
        retrieved_evidence=evidence or "(no retrieved evidence)",
    )
    draft = llm.infer([prompt])[0].strip()
    usage = getattr(llm, "last_usage", {}) or {}
    label = _valid_option_label(draft)
    route_info = route.as_dict()
    route_info["security_reviews"] = []
    route_info["anti_leakage_security"] = "disabled"
    return label, sources, route_info, usage, label

def _split_docx_items(text: str):
    blocks = re.split(r'\n(?=\s*(?:\d{1,3}[\.、)]|第\s*\d+\s*题|问题[:：]|案例))', text)
    return [b.strip() for b in blocks if len(b.strip()) >= 8][:40]

def _compact_text(text: str, limit: int = 12000) -> str:
    text = re.sub(r'[ \t]+', ' ', text or '')
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = text.strip()
    return text[:limit]

def _extract_text_from_docx(raw: bytes) -> str:
    import docx
    d = docx.Document(io.BytesIO(raw))
    parts = []
    for p in d.paragraphs:
        if p.text.strip():
            parts.append(p.text.strip())
    for table in d.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)

def _extract_text_from_pdf(raw: bytes) -> str:
    parts = []
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                if t.strip():
                    parts.append(t.strip())
    except Exception:
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw))
            for page in reader.pages:
                t = page.extract_text() or ""
                if t.strip():
                    parts.append(t.strip())
        except Exception:
            pass
    return "\n".join(parts)

def _ocr_image(raw: bytes) -> str:
    """Extract Chinese/English text locally with a cached RapidOCR engine."""
    global _rapidocr_engine
    try:
        from PIL import Image, ImageOps
        from rapidocr import RapidOCR

        image = Image.open(io.BytesIO(raw))
        image = ImageOps.exif_transpose(image)
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("image dimensions exceed the configured pixel limit")
        image.load()
        rgb = np.asarray(image.convert("RGB"))

        # RapidOCR model loading is relatively expensive; reuse one local engine.
        with _rapidocr_lock:
            if _rapidocr_engine is None:
                _rapidocr_engine = RapidOCR()
            result = _rapidocr_engine(rgb)

        texts = tuple(getattr(result, "txts", ()) or ())
        scores = tuple(getattr(result, "scores", ()) or ())
        lines = []
        for index, value in enumerate(texts):
            text = str(value or "").strip()
            score = float(scores[index]) if index < len(scores) else 1.0
            if text and score >= RAPIDOCR_MIN_CONFIDENCE:
                lines.append(text)
        return "\n".join(lines)
    except Exception as e:
        print("RapidOCR unavailable or failed:", e)
        return ""

def _vision_translate_image(raw: bytes, filename: str = "") -> str:
    """Use local Ollama vision as a fallback image-to-text translator."""
    try:
        import requests
        model_name = os.environ.get("VISION_TRANSLATION_MODEL", GENERATION_MODEL)
        s = requests.Session()
        s.trust_env = False
        prompt = (
            "You are an OCR and document-transcription assistant for a nursing education system. "
            "Transcribe all visible Chinese/English text in this image. If it is an exam question, "
            "preserve the stem, options, student marks, and any answer or explanation if visible. "
            "For a table, chart, diagram, or clinical illustration, also describe its visible labels "
            "and key visual structure without inferring a diagnosis. "
            "Return plain text only; do not solve the question."
        )
        payload = {
            "model": model_name,
            "messages": [{
                "role": "user",
                "content": prompt,
                "images": [base64.b64encode(raw).decode("ascii")],
            }],
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "top_p": 0.8, "num_predict": 2048},
        }
        r = s.post("http://127.0.0.1:11434/api/chat", json=payload, timeout=180)
        r.raise_for_status()
        return ((r.json().get("message") or {}).get("content") or "").strip()
    except Exception as e:
        print("vision translation failed:", filename, e)
        return ""

def extract_upload_text(raw: bytes, filename: str = "", content_type: str = "") -> str:
    ext = os.path.splitext((filename or "").lower())[1]
    text = ""
    if ext in [".docx"]:
        text = _extract_text_from_docx(raw)
    elif ext in [".pdf"]:
        text = _extract_text_from_pdf(raw)
    elif ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"] or (content_type or "").startswith("image/"):
        text = _ocr_image(raw)
        if len(text.strip()) < 12:
            text = _vision_translate_image(raw, filename)
    else:
        for enc in ["utf-8", "gb18030", "utf-16"]:
            try:
                text = raw.decode(enc)
                break
            except Exception:
                continue
    return _compact_text(text)

def _parse_debrief_sections(output: str):
    def section(head, nexts):
        text = str(output or "").replace("\r", "")
        m = re.search(rf"^\s*{re.escape(head)}\s*[:：]?\s*$", text, re.M)
        if not m:
            return ""
        start, end = m.end(), len(text)
        for n in nexts:
            mm = re.search(rf"^\s*{re.escape(n)}\s*[:：]?\s*$", text[start:], re.M)
            if mm:
                end = min(end, start + mm.start())
        return text[start:end].strip()
    def lines(block):
        out = []
        for ln in str(block or "").splitlines():
            ln = re.sub(r'^\s*\d+[\.．、)]\s*', '', ln.strip())
            ln = re.sub(r'^(概念识别|推理校准|临床迁移)\s*[:：]\s*', '', ln)
            if ln:
                out.append(ln)
        return out[:3]
    return {
        "questions": lines(section("复盘问题", ["复盘问题解释", "学习建议", "依据来源", "Evidence Sources"])),
        "explanations": lines(section("复盘问题解释", ["学习建议", "依据来源", "Evidence Sources"])),
        "learning": section("学习建议", ["依据来源", "Evidence Sources"]),
    }

def _compact_qids(sources):
    qids, seen = [], set()
    for source in sources or []:
        m = re.search(r"qid\s*=\s*([A-Za-z0-9_-]+)", str(source), re.I)
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            qids.append(f"qid={m.group(1)}")
    return qids


def learner_release(output: str, sources, route_info: dict) -> dict:
    """Return only identifiers and release status to the learner.

    Passage text and review records stay out of the response. An operator can
    write them to a private directory by setting DEBRIEF_AUDIT_DIR.
    """
    reviews = list((route_info or {}).get("security_reviews") or [])
    audit_dir = os.environ.get("DEBRIEF_AUDIT_DIR", "").strip()
    if audit_dir:
        path = Path(audit_dir)
        path.mkdir(parents=True, exist_ok=True)
        record = {
            "task_type": (route_info or {}).get("task_type"),
            "retrieval_mode": (route_info or {}).get("retrieval_mode"),
            "sources": _compact_qids(sources),
            "security_reviews": [
                {
                    "safe": item.get("safe"),
                    "risk_type": item.get("risk_type"),
                    "iteration": item.get("iteration"),
                    "human_review_required": item.get("human_review_required"),
                    "released": item.get("released"),
                    "case_id": item.get("case_id"),
                }
                for item in reviews
            ],
        }
        with (path / "debrief_audit.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {
        "output": output,
        "sources": _compact_qids(sources),
        "task_type": (route_info or {}).get("task_type"),
        "retrieval_mode": (route_info or {}).get("retrieval_mode"),
        "human_review_required": any(bool(item.get("human_review_required")) for item in reviews),
    }

class DebriefRequest(BaseModel):
    stage: str = "debriefing_question_generation"
    exam_content: str = ""
    student_query: str = ""
    learner_error: str = ""
    student_response: str = ""
    subject_domain: str = ""
    ncjmm_process: str = ""
    item_type: str = ""
    dialogue_history: str = ""
    alignment_anchors: str = ""

@app.post("/debrief/rewrite")
async def debrief_rewrite(req: DebriefRequest):
    """复盘问题实时改写 / 交互后解析(Agentic-RAG + 反泄露安全改写)。"""
    if None in (faissretriever, bm25, llm, rerank):
        raise HTTPException(status_code=500, detail="Components not initialized")
    out, sources, route = await asyncio.to_thread(
        run_debrief,
        stage=req.stage,
        exam_content=req.exam_content,
        student_query=req.student_query,
        student_response=req.student_response,
        dialogue_history=req.dialogue_history,
        alignment_anchors=req.alignment_anchors,
        learner_error=req.learner_error,
        subject_domain=req.subject_domain,
        ncjmm_process=req.ncjmm_process,
        item_type=req.item_type,
    )
    released = learner_release(out, sources, route)
    return {"stage": req.stage, **released}

@app.post("/debrief/upload")
async def debrief_upload(file: UploadFile = File(...)):
    """上传试卷/错题文档或图片 -> 逐题改写为不泄露原题的复盘问题。"""
    if None in (faissretriever, bm25, llm, rerank):
        raise HTTPException(status_code=500, detail="Components not initialized")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="上传文件超过大小限制")
    text = await asyncio.to_thread(
        extract_upload_text, raw, file.filename or "", file.content_type or "")
    if not text.strip():
        raise HTTPException(status_code=400, detail="无法从上传文件中提取文本")
    cards = []
    for it in _split_docx_items(text):
        out, sources, route = await asyncio.to_thread(
            run_debrief,
            "post_interaction_explanation",
            it,
            "请将上传的错题或试卷片段改写为三个不泄露原题与答案的复盘问题，并给出复盘问题解释、学习建议和依据来源。",
            "",
            "",
            "",
        )
        parsed = _parse_debrief_sections(out)
        released = learner_release(out, sources, route)
        cards.append({
            "q": "；".join(parsed["questions"]),
            "questions": parsed["questions"],
            "explanations": parsed["explanations"],
            "learning": parsed["learning"],
            **released,
        })
    return {"count": len(cards), "cards": cards}

@app.post("/agentic/upload")
async def agentic_upload(
    file: UploadFile = File(...),
    query: str = Form(""),
    mode: str = Form("chat"),
    stage: str = Form("post_interaction_explanation"),
    session_id: str = Form(""),
):
    """Translate uploaded document/image and feed the result to Agentic-RAG."""
    if None in (faissretriever, bm25, llm, rerank, session_manager):
        raise HTTPException(status_code=500, detail="Components not initialized")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="上传文件超过大小限制")
    text = await asyncio.to_thread(
        extract_upload_text, raw, file.filename or "", file.content_type or "")
    if not text.strip():
        raise HTTPException(status_code=400, detail="无法从上传文件中提取文本")
    if mode == "debrief":
        out, sources, route = await asyncio.to_thread(
            run_debrief,
            stage,
            text,
            query or "请根据上传内容生成不泄露原题和答案的考后复盘问题、复盘问题解释、学习建议和依据来源。",
            "",
            "",
            "",
        )
        parsed = _parse_debrief_sections(out)
        released = learner_release(out, sources, route)
        return {
            "mode": mode,
            "filename": file.filename,
            "questions": parsed["questions"],
            "explanations": parsed["explanations"],
            "learning": parsed["learning"],
            **released,
        }
    session = session_manager.get_session(session_id or f"upload_{int(time.time()*1000)}")
    question = (query or "请根据上传内容进行护理知识问答和学习解释。").strip()
    rag_query = f"{question}\n\n上传文件转译文本：\n{text}"
    answer = await asyncio.to_thread(process_query, rag_query, faissretriever, bm25, llm, rerank, session)
    return {
        "mode": mode,
        "filename": file.filename,
        "answer": answer,
        "sources": [],
    }

def initialize_components():
    """初始化所有组件"""
    global faissretriever, bm25, llm, rerank, session_manager

    base = "."
    m3e = base + "/pre_train_model/m3e-large"
    bge_reranker_large = base + "/pre_train_model/bge-reranker-large"

    with open("data_splits.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    faissretriever = FaissRetriever(m3e, data)
    bm25 = BM25(data)
    llm = ChatLLM(
        model=GENERATION_MODEL,
        temperature=GENERATION_TEMPERATURE,
        top_p=GENERATION_TOP_P,
        max_tokens=GENERATION_MAX_TOKENS,
    )
    rerank = reRankLLM(bge_reranker_large)
    session_manager = SessionManager()

async def stream_cli_response(answer_generator):
    """命令行模式下的流式输出"""
    answer = []
    print("\n答案：", end="", flush=True)
    async for token in answer_generator:
        print(token, end="", flush=True)
        answer.append(token)
    print("\n")
    return "".join(answer)

async def run_cli():
    """运行命令行交互模式"""
    print("初始化组件中...")
    initialize_components()
    print("初始化完成！")

    session = ChatSession("cli_session")

    while True:
        query = input("\n请输入问题 (输入'quit'退出，'clear'清除历史): ")
        if query.strip().lower() == 'quit':
            break
        elif query.strip().lower() == 'clear':
            session = ChatSession("cli_session")
            print("已清除对话历史")
            continue
        elif not query.strip():
            continue

        try:
            answer = await stream_cli_response(
                stream_process_query(
                    query, faissretriever, bm25, llm, rerank, session
                )
            )
            print("\n当前对话历史：")
            print(session.get_history_string())
        except Exception as e:
            print(f"Error: {str(e)}")
            try:
                print("\nFallback到基础模型...")
                answer = await stream_cli_response(
                    llm.stream_generate(query, history=session.get_history_string())
                )
            except Exception as e2:
                print(f"Fallback Error: {str(e2)}")
@app.get("/")
@app.get("/LLM-QA/frontend/index.html")
async def serve_frontend():
    frontend_path = os.path.join("frontend", "index.html")
    if os.path.exists(frontend_path):
        return FileResponse(frontend_path)
    raise HTTPException(status_code=404, detail="前端页面未找到")

if __name__ == "__main__":
    mode = input("请选择运行模式 (1: Web服务器, 2: 命令行界面): ").strip()
    if mode == "1":
        print("启动Web服务器模式...")
        uvicorn.run(app, host='0.0.0.0', port=5000)
    else:
        asyncio.run(run_cli())
