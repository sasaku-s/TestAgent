# TestAgent

可移植、多数据源隔离的企业级 Agentic RAG 骨架（与 `obsidian-agentic-rag` 完全隔离）。

## 双轨数据架构

1. **非结构化文档通道（`.md` / `.txt` / `.pdf` / `.docx`）→ 混合检索 RAG**：
   - BM25 + Chroma 向量双路召回 → RRF 融合 → 可插拔 Rerank 精排 → 来源多样性与邻域扩展 → CRAG 自动改写重搜。
2. **结构化表格与业务数据库通道（`.xlsx` / `.csv` + 外部只读数据库）→ SQL 精确分析**：
   - 本地 Excel / CSV 经表头定位、末尾汇总行剥离与类型推断后增量同步进 **DuckDB**，同时把“表结构名片”写入 Chroma 辅助语义发现。
   - 外部 SQLite / MySQL / PostgreSQL 通过 `workspace.yaml` 的 `databases` 配置挂接（连接串支持 `${ENV_VAR}` 引用 `.env`），支持 `allow_tables` / `deny_tables` 表级 ACL。
   - 内置 4 道 SQL 安全护栏：仅允许单条 `SELECT` / `WITH`、拦截写操作与本地文件读取函数（如 `read_csv_auto`）、校验表级 ACL、强制最多返回 50 行。
3. **可移植工作区与模型切换**：
   - `.env` 管密钥与模型地址（`EMBED_PROVIDER=local|api`、`RERANK_PROVIDER=local|api|none`），`workspace.yaml` 管资料库目录、数据库连接与隔离存储路径。

## 快速开始

1. 复制配置模板并按需修改：
   - `.env.example` → `.env`
   - `workspace.example.yaml` → `workspace.yaml`（可选）
2. 启动命令行或 Web 界面：
   ```bash
   python main.py
   python main.py --config ./other_workspace.yaml
   streamlit run web_ui.py
   ```

## 依赖分层

- `requirements.txt`：轻量核心运行依赖（API 模式下零 PyTorch 依赖，约 250~350MB）。
- `requirements-local.txt`：在核心依赖基础上追加 `sentence-transformers`，供 `EMBED_PROVIDER=local` 或 `RERANK_PROVIDER=local` 纯离线环境按需安装。

## 打包与部署

项目提供两条独立部署路线，均已内置启动前预检（`python -m core.preflight`）与 Windows SOCKS 代理环境变量防冲突清理：

1. **Docker + Compose 容器化部署**：详见 [deploy_docker/README.md](deploy_docker/README.md)（镜像与 `docs/`、`data/`、`models/` 状态完全分离，内置中文字体与健康检查）。
2. **Windows 免安装绿色便携包**：详见 [deploy_windows_portable/README.md](deploy_windows_portable/README.md)（基于官方 Python Embeddable Package，解压填好 `.env` 后双击 `start_web.bat` 即可使用）。
