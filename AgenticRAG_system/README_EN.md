# Agentic-RAG Post-Examination Debriefing System

[中文](README.md) | [English](README_EN.md)

This repository provides the implementation of an Agentic-RAG system for post-examination debriefing in nursing education. The system integrates intent routing, BM25 and dense-vector retrieval, knowledge graph-enhanced retrieval, response generation, and examination-content safety review.

The NEKG extraction workflow uses `gpt-5.5` with a temperature of 0.2. BM25 and dense-vector retrieval results are combined using reciprocal rank fusion. RAGAS evaluation uses `glm-5` with a temperature of 0.2 and `k=10`. For the NNLE accuracy benchmark, the anti-leakage security module is disabled, while intent routing, retrieval, and generation remain active. Outputs that are not a single option label stay in the denominator and are scored incorrect.

## Repository Contents

- `src/`: debriefing APIs, intent routing, retrieval, reranking, local generation, and anti-leakage review.
- `knowledge_graph/`: Markdown parsing, entity-relation extraction, and Neo4j import scripts.
- `evaluation/`: retrieval ablation, RAGAS evaluation, and NNLE evaluation scripts.

The `/debrief/rewrite` endpoint accepts examination content, learner-error information, subject domain, NCJMM process, item type, learner reflection, and private alignment information. The generation module produces three progressive questions for conceptual identification, reasoning calibration, and clinical transfer. During the post-interaction stage, it also returns matched explanations, learning recommendations, and traceable evidence sources. Drafts that fail review are rewritten up to three times. If risk remains, the draft is withheld and referred for human review.

## Required Private Resources

The following resources must be prepared locally and are not included in this repository:

- `data_splits.json`
- `faiss_index/`
- `pre_train_model/m3e-large/`
- `pre_train_model/bge-reranker-large/`
- `private_data/NEKG/graph_full.json`
- `private_data/NEKG/node_provenance.json`

In the post-examination debriefing setting, authorized and expert-reviewed item banks, answer keys, and explanations may be incorporated into the private knowledge base.

## Local Setup

Statistical analyses use Python 3.13. Copy `.env.example` to a local `.env` file.

```bash
python -m pip install -r requirements.txt
python tools/check_langchain_environment.py
uvicorn main:app --app-dir src --host 127.0.0.1 --port 5000
```
