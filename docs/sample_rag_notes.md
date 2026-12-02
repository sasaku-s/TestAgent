# Agentic RAG 与多租户安全设计示例笔记

## 混合检索与 RRF 融合

单纯使用中文 Embedding 模型（如 `BAAI/bge-small-zh-v1.5`）做向量检索时，对同义改写效果很好，但遇到英文专有名词、函数名或编号（例如 `InjectedState`、`recursion_limit`）时容易漏召回。

通过引入 BM25 关键词检索与向量检索并行召回，再使用 RRF（Reciprocal Rank Fusion，倒数排名融合）按名次累加 `1 / (60 + rank)`，可以规避两种检索分数量纲不同、方向相反的问题。

## Rerank 交叉编码器精排

在混合检索召回前 12 条候选后，使用 `CrossEncoder`（如 `BAAI/bge-reranker-base`）将 `(query, chunk)` 拼接进行交互式精排，最终截断输出最相关的前 4 条送入大模型上下文，显著提升回答准确率并降低幻觉。

## InjectedState 防越权机制

在多租户 Agent 系统中，绝不能将 `user_id` 暴露给大模型的工具参数 JSON Schema。应使用 LangGraph 的 `Annotated[str, InjectedState("user_id")]` 由后端状态自动注入身份参数，从协议层杜绝提示词诱导越权。
