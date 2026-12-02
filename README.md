# TestAgent

可移植、多工作区隔离的企业级 Agentic RAG 实验骨架（与 `obsidian-agentic-rag` 完全隔离）。

## 核心特性

- **工作区档案隔离（`.env` + `workspace.yaml`）**：密钥与模型地址走 `.env`，资料库目录、忽略规则、人设模板与持久化目录（`chroma_db/`、`checkpoints.db`、`uploads/`、`users/`）按 `storage.storage_dir` 收口隔离。
- **双模式可插拔 Embedding / Rerank**：支持 `local`（懒加载 `sentence-transformers`）与 `api`（OpenAI 兼容 `/embeddings`、标准 `/rerank` 接口），API 模式下无需加载 PyTorch。
- **存储接口解耦（`core/storage/`）**：通过 `DocumentStore` / `MemoryStore` Protocol 将编排层、工具层与底层 Chroma 后端隔离，便于后续扩展 DuckDB、pgvector 或外部数据库。
- **Agentic RAG 全流程**：BM25 + 向量双路召回、RRF 融合、Rerank 精排、邻域扩展、`content_and_artifact` CRAG 改写重搜、多租户长期记忆（语义冲突消解 + `interrupt()` 审批）、受控联网与多格式导出。

## 快速开始

1. 复制配置模板并填入 API Key：
   - `.env.example` → `.env`
   - `workspace.example.yaml` → `workspace.yaml`（可选，不建则使用内置默认配置）
2. 启动命令行或 Web 界面：
   ```bash
   python main.py
   python main.py --config ./other_workspace.yaml
   streamlit run web_ui.py
   ```
