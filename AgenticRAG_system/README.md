# Agentic-RAG考后复盘系统

[中文](README.md) | [English](README_EN.md)

本仓库提供护理教育考后复盘Agentic-RAG系统的实现代码。系统整合意图路由、BM25与稠密向量检索、知识图谱增强检索、响应生成和考试内容安全审查。

系统使用`gpt-5.5`和0.2温度抽取NEKG，通过RRF融合BM25与稠密向量检索结果，并使用`glm-5`、0.2温度和`k=10`开展RAGAS评价。NNLE答题准确率评测关闭反泄露安全模块，保留意图路由、检索和生成；无法解析为单一选项的输出计入分母并记为不正确。

## 已包含内容

- `src/`：复盘接口、意图路由、检索、重排序、本地生成和防泄露审查代码。
- `knowledge_graph/`：Markdown解析、实体关系抽取和Neo4j导入脚本。
- `evaluation/`：检索消融、RAGAS和NNLE评测脚本。

`/debrief/rewrite`接口支持考试内容、学习者错误信息、学科领域、NCJMM过程、题型、学习者互动回答和内部对齐信息。生成模块据此形成概念识别、推理校准和临床迁移三个递进问题，并在交互后阶段返回对应解释、学习建议和可追溯来源。未通过审查的草稿最多内部改写三次；三次后仍存在风险时暂缓发布，并转交人工复核。

## 本地运行所需的私有资源

运行系统需要在本地另行准备以下资源：

- `data_splits.json`
- `faiss_index/`
- `pre_train_model/m3e-large/`
- `pre_train_model/bge-reranker-large/`
- `private_data/NEKG/graph_full.json`
- `private_data/NEKG/node_provenance.json`

在考后复盘场景中，经过授权和专家审核的题库、标准答案及解析可作为私有知识库的一部分。

## 环境配置

统计分析使用Python 3.13。可将`.env.example`复制为本地`.env`。

```bash
python -m pip install -r requirements.txt
python tools/check_langchain_environment.py
uvicorn main:app --app-dir src --host 127.0.0.1 --port 5000
```
