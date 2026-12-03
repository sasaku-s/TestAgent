# Docker 容器化部署说明（TestAgent）

本目录提供开箱即用的容器化编排方案，采用**镜像无状态、数据全挂载**原则：升级镜像不丢知识库索引、DuckDB 台账和历史会话。

## 一、快速启动（轻量 API 模式，推荐）

1. 复制环境配置文件并填写真实 API Key：
   ```bash
   cp .env.example .env
   ```
   至少填写 `LLM_API_KEY`，以及 `EMBED_API_KEY` / `RERANK_API_KEY`（若与硅基流动通用，两处填同一个 Key 即可）。
2. 把需要入库的文档（`.md` / `.txt` / `.pdf` / `.docx` / `.xlsx` / `.csv`）放进项目根目录的 `../docs/`。
3. 在 `deploy_docker/` 目录下构建并后台启动：
   ```bash
   docker compose up -d --build
   ```
4. 浏览器访问 `http://127.0.0.1:8501`。

## 二、常见定制构建参数

可在 `deploy_docker/.env` 中调整后重新执行 `docker compose up -d --build`：

- **国内加速构建**：取消注释 `PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple`。
- **纯离线本地模型镜像**（会安装 PyTorch + `sentence-transformers`，镜像体积较大）：
  设置 `INSTALL_LOCAL_MODELS=true`，并把 `EMBED_PROVIDER=local`、`RERANK_PROVIDER=local`。可将宿主机已有权重放到 `../models/` 挂载复用。
- **连接外部 MySQL / PostgreSQL 业务库**：
  设置 `INSTALL_DB_DRIVERS=true` 以预装 `pymysql` 与 `psycopg[binary]`，再在 `workspace.docker.yaml` 中配置 `databases` 并在 `.env` 填入连接串。

## 三、持久化挂载对应关系

| 宿主机路径 | 容器内路径 | 用途 |
| :--- | :--- | :--- |
| `../docs` | `/app/docs` | 原始业务文档与表格台账 |
| `../data` | `/app/data` | Chroma 向量库、DuckDB (`tables.duckdb`)、对话存档 (`checkpoints.db`)、用户上传与导出 |
| `./workspace.docker.yaml` | `/app/workspace.yaml` | 容器工作区档案（只读挂载） |
| `../models` | `/app/models` | 本地模型缓存目录（仅 `local` 模式用到） |

## 四、常用运维命令

```bash
# 查看启动预检与运行日志
docker compose logs -f

# 进入命令行交互模式（跳过网页直接跑 CLI）
docker compose run --rm test-agent python main.py --config /app/workspace.yaml

# 停止并清理容器（挂载在宿主机的 docs / data 不会受影响）
docker compose down
```
