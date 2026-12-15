<div align="center">

# TestAgent

**面向企业多源数据的生产级双轨 Agentic RAG 与只读 SQL 混合分析框架**

将非结构化文档知识库（Hybrid RAG + CRAG）与结构化台账 / 外部业务库（DuckDB + 只读 SQL AST 护栏）统一编排于 LangGraph 状态机，兼顾精确计算、安全纵深防御与轻量可移植部署。

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C?style=flat-square)](https://github.com/langchain-ai/langgraph)
[![DuckDB](https://img.shields.io/badge/Tabular-DuckDB%20%2B%20SQLAlchemy-FFF000?style=flat-square&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![Chroma](https://img.shields.io/badge/Vector%20Store-Chroma%20%2B%20BM25-FF6F00?style=flat-square)](https://www.trychroma.com/)
[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-158%2F158%20Passed-2EA44F?style=flat-square)](#自动化评测与实测基准)
[![E2E Eval](https://img.shields.io/badge/E2E%20Eval-12%2F12%20(100%25)-2EA44F?style=flat-square)](#自动化评测与实测基准)
[![BS-Finance](https://img.shields.io/badge/BS--Finance%20Subset-15%2F15%20(100%25)-2EA44F?style=flat-square)](#自动化评测与实测基准)

[界面实录](#界面与双轨运行实录) · [架构设计](#系统架构) · [核心能力](#核心工程亮点) · [实测基准](#自动化评测与实测基准) · [工程权衡](#关键工程权衡) · [快速开始](#快速开始) · [部署方案](#容器化与绿色便携部署) · [架构深挖](docs/blog/testagent-dual-track-architecture.md)

</div>

---

## 为什么做 TestAgent

真实业务场景里的问答很少只落在单一介质上：制度规范散落在 PDF / Word / Markdown 中，明细与汇总数据躺在 Excel 脏表或线上 ERP 数据库里，而一次业务判断往往需要**同时查规章口径、算精确数值、做跨源比对**。

单纯把表格塞进向量库，聚合计算容易幻觉；直接把 LLM 连上生产数据库，又面临越权读表、SQL 注入与写操作风险。**TestAgent** 围绕这一矛盾构建了完整的工程闭环：

- **双轨数据引擎**：文档走“自然边界递归切块 → BM25 + 向量双路召回 → RRF 融合 → Rerank 精排 → CRAG 批内纠错”；表格与业务库走“自动清洗入 DuckDB + 外部只读连接 + 表名片跨轨发现 + SQL 精确执行”。
- **Fail-closed 安全纵深**：5 道基于 `sqlglot` AST 的确定性 SQL 护栏、DuckDB 外部访问硬关闭、后端 `InjectedState` 多租户隔离、高危操作 LangGraph `interrupt()` 人工审批、限时受控联网与防 SSRF。
- **生产级性能与可靠性**：两阶段乐观快照异步上下文压缩（CAS 提交 + 硬上限熔断）、线程隔离 SQLite WAL Checkpointer、两阶段 Manifest 原子增量同步与 BM25 不可变快照热切换、Prompt Cache 分层拼装。
- **零改造可移植**：一份 `workspace.yaml` 物理隔离不同资料库的向量库、DuckDB、会话存档与上传目录；API 模式下零 PyTorch 依赖（约 250~350MB），提供 Docker Compose 与 Windows 免安装绿色包双部署路线。

---

## 界面与双轨运行实录

<div align="center">
  <img src="assets/webui_demo.gif" alt="TestAgent Streamlit Web 控制台交互实录（双轨 RAG + 只读 SQL 协同与 LangGraph interrupt 人工审批中断）" width="100%" />
  <br />
  <sub>交互实录：一镜涵盖双轨协同（并行调用 <code>search_knowledge_base</code> 制度检索与 <code>query_data_table</code> DuckDB 只读 SQL 汇总核算）及 LangGraph <code>interrupt()</code> 高危操作人工审批中断与安全取消续跑。</sub>
</div>

<details>
<summary>查看静态功能标注图（webui_demo.png）</summary>

<div align="center">
  <img src="assets/webui_demo.png" alt="TestAgent Streamlit Web 控制台实测界面（带双轨工具调用轨迹与只读 SQL 护栏标注）" width="100%" />
  <br />
  <sub>真实运行截屏：单轮对话并行触发混合检索（<code>search_knowledge_base</code>）与 DuckDB 只读 SQL（<code>list_data_tables</code> / <code>query_data_table</code>），全链路工具轨迹可折叠溯源。</sub>
</div>

</details>

---

## 系统架构

<div align="center">
  <img src="assets/architecture.png" alt="TestAgent 系统架构：交互入口与运行时治理、LangGraph 状态机编排、轨道 A 文档 RAG 与轨道 B 结构化表格 / 业务库" width="100%" />
  <br />
  <sub>架构总览：请求经预检与并发控制进入 LangGraph 状态机，工具调用分流到文档 RAG 与只读 SQL 双轨引擎；虚线表示锁外异步压缩提交与 <code>table://</code> 跨轨结构名片发现。</sub>
</div>

<details>
<summary>查看文本版架构流程图（Mermaid 源码）</summary>

```mermaid
flowchart TB
    subgraph Entry["交互入口与运行时治理"]
        UI["Streamlit Web UI<br/>流式输出 · 文件上传 · 审批卡片"]
        CLI["CLI 交互终端<br/>/user · /web · /sync"]
        PRE["启动预检 & 并发控制<br/>Preflight · Per-Thread Lock · ThreadLocal SQLite WAL"]
    end

    subgraph Graph["LangGraph 状态机编排 (agent.py)"]
        direction LR
        START_NODE(("START")) --> COMP["compress<br/>异步后置压缩 / 硬上限熔断"]
        COMP --> MODEL["model<br/>Prompt Cache 分层<br/>Observation Masking<br/>动态工具集绑定"]
        MODEL -->|"tool_calls"| TOOLS["tools (10 Tools)<br/>RAG · SQL · Memory · Export · Web"]
        MODEL -->|"回答就绪"| END_NODE(("END"))
        TOOLS -->|"route_after_tools<br/>批内汇总判定"| ROUTE{"命中/成功?"}
        ROUTE -->|"是 / 达重试上限"| MODEL
        ROUTE -->|"低分且未重试"| REWRITE["rewrite (CRAG)<br/>FastLLM 关键词改写重搜"]
        REWRITE --> MODEL
        END_NODE -.->|"锁外生成摘要 + CAS 原子提交"| ASYNC["后台乐观快照压缩"]
    end

    subgraph TrackA["轨道 A · 非结构化文档 RAG"]
        DOC["Markdown / TXT / PDF / DOCX"] --> CHUNK["自然边界递归切块<br/>Markdown 表格保护 + CHUNK_PROFILE"]
        CHUNK --> HYBRID["BM25 不可变快照 + Chroma 向量<br/>RRF 融合 → 可插拔 Rerank"]
    end

    subgraph TrackB["轨道 B · 结构化表格与业务库"]
        TAB["脏 Excel / CSV 自动清洗<br/>去合并标题 · 剥合计行 · 护前导零"] --> DUCK["本机 DuckDB<br/>enable_external_access=false"]
        EXT["外部只读库<br/>SQLite / MySQL / PostgreSQL"] --> GUARD["5 道 sqlglot AST 护栏<br/>单语句白名单 · 表级 ACL · 限 50 行"]
        DUCK --> GUARD
        DUCK -.->|"table:// 结构名片"| HYBRID
    end

    Entry --> Graph
    TOOLS --> TrackA
    TOOLS --> TrackB
```

</details>

---

## 核心工程亮点

### 1. 双轨混合检索与自然边界递归切块
- **自然边界递归切块（`_recursive_split`）**：按“段落 → 换行 → 句末标点 → 子句标点 → 字符兜底”分层切分，保护小数点（如 `48,388.22`）不被误拆；Markdown 表格整表保护，超长表按行切分并自动续接表头。
- **参数化与指纹感知重切**：`CHUNK_SIZE / CHUNK_OVERLAP / MIN_CHUNK_CHARS` 支持 `环境变量 > .env > workspace.yaml > 默认 400/60/20` 分层覆写与边界钳制；元数据写入 `CHUNK_PROFILE` 指纹，参数变更时 `sync()` 自动全量重切并清理尾块，未变时按哈希快速跳过。
- **批内汇总 CRAG 纠错**：`route_after_tools` 汇总整批并行工具结果并结合正向成功特征判定，仅当整批无高分检索且无 SQL 成功返回时才触发改写重搜（单轮最多 1 次），彻底消除并行批次误触发 CRAG 空转。

### 2. 结构化脏表清洗与 5 道 Fail-closed SQL 护栏
- **脏表自动规整**：解析本地 `.xlsx` / `.csv` 时自动定位真实表头、去除合并大标题、剥离末尾“合计/总计/小计”汇总行、保留编号前导零（如 `0012`），增量写入本机 DuckDB 并生成 `table://` 表结构名片注入向量库辅助跨轨发现。
- **SQL 工具链路步数减负**：`list_data_tables` 单次拉取并展示字段类型与窄命中兜底提示；`describe_table` 支持单次批量查 ≤5 张表（共享外部库连接与 Inspector、逐表独立 ACL）；配合系统提示词通用 SQL 纪律，将博金杯复杂 SQL 题平均工具调用步数压降 **36.4%**。
- **5 道确定性 SQL 护栏（`core/tabular/sql_guard.py`）**：
  1. 状态机剥离注释与字面量，禁止分号多语句拼接，强制 `SELECT` / `WITH` 前缀；
  2. 前置正则快筛写操作、系统命令与本地文件读取函数；
  3. **`sqlglot` 方言感知 AST 白名单校验（Fail-closed）**：仅允许 `Select` 及集合运算，覆盖隐式逗号 JOIN、词法作用域 CTE 遮蔽防御（含 `WITH RECURSIVE` 锚点校验）、路径字面量表源拦截、系统 schema/表/函数前缀黑名单；
  4. 表级 `allow_tables` / `deny_tables` ACL 校验与内部元数据表保护，同时在 DuckDB 层强制 `enable_external_access=false`；
  5. 校验通过后返回去注释的原始 `cleaned_sql`（绝不信任 AST 重写结果），结果集硬上限 50 行与执行超时控制。

### 3. 多租户安全、长期记忆与人机协同审批（HITL）
- **后端强制租户隔离**：所有记忆、联网与导出工具均通过 LangGraph `InjectedState("user_id")` 由服务端注入身份，LLM 无法伪造或跨租户读写。
- **语义冲突消解与人工审批**：`remember_user_fact` 写入前检索最相近旧记忆，通过 LLM 判定 `ADD / UPDATE / DELETE / NONE` 避免记忆污染；高危操作 `clear_my_memories` 触发 LangGraph `interrupt()` 挂起图状态，待前端审批卡片或 CLI 确认后通过 `Command(resume=...)` 安全续跑。
- **受控联网与防 SSRF**：默认关闭且模型无权自行打开，仅能由用户限时授权；网页抓取内置私网 IP / 回环地址拦截。

### 4. 异步乐观快照压缩与存储层高并发加固
- **两阶段乐观快照异步压缩**：常规对话超 `12,000` 字阈值时不再阻塞前台回答——回合结束后在 `thread_lock` 内拍快照、锁外调 `fast_llm` 生成摘要、再次拿锁执行 **CAS 校验**（检查无挂起 `interrupt`、summary 未漂移、头部消息 ID 一致、尾消息守卫），按“先归档原文至磁盘、再 `update_state`”提交，异常时自动放弃绝不丢原文；超过 `30,000` 字硬上限时自动触发图内同步熔断。
- **线程隔离 Checkpointer**：`ThreadLocalSqlitePool` + `ThreadSafeSqliteSaver` 为每线程分配独立 SQLite 连接（WAL + `busy_timeout`），支持多用户并发与后台压缩安全写库，`atexit` 优雅排空在途任务。
- **原子增量同步与无锁读**：两阶段 Manifest（`mtime_ns + size` 快扫，仅入库成功后提交哈希）保证失败不污染旧索引；Chroma 拆分 `_client / _sync / _bm25` 三锁，同步不阻塞在线检索，单次检索固定不可变 BM25 快照并在同步尾段原子热切换。
- **Prompt Cache 分层与 Observation Masking**：静态 `BASE_SYSTEM_PROMPT` 严格居首，低频 `<runtime_context>` 紧随其后，CRAG 反馈在视图层浅拷贝挂载至检索 `ToolMessage` 保持前缀稳定；超过 300 字的旧轮次工具返回自动折叠以节省上下文 Token。

---

## 自动化评测与实测基准

项目内置完全隔离的评测沙盒（`evals/`，不污染正式 `docs/` 与 `data/`），覆盖**单元测试、离线确定性护栏、多源端到端、公开金融子集、切块消融、FastLLM 成本/质量与底层性能压测**。

### 1. 综合质量与安全评测

| 评测套件 | 脚本 | 核心范围 | 实测结果 |
| :--- | :--- | :--- | :--- |
| **全量单元测试** | `unittest discover -s tests` | 切块、SQL AST 护栏、CRAG 路由、FastLLM、异步压缩、并发入库、SQLite 连接池 | **158 / 158 OK**（`16.3s`） |
| **离线确定性评测** | `evals/eval_offline.py` | 脏 Excel 清洗（5 项）、恶意 SQL 攻击（10 项）与合法边界 SQL（4 项）、混合检索与 `table://` 发现 | 清洗 **5/5** · 攻击拦截 **10/10**（0 误杀）· Hit@4 **100%** / MRR **1.0** |
| **多源端到端评测** | `evals/eval_e2e.py` | 纯文档（`doc`）、结构化（`sql`）、跨源联动（`cross`）、越权与超纲拒答（`security`） | **12 / 12（100%）** · 路由/事实/安全均 `100%` · 均耗时 `18.26s` |
| **博金杯金融子集** | `evals/eval_bs_subset.py` | 6 SQL + 5 长招股书文档 + 2 超纲 + 2 安全红队（基于公开 `bs_challenge_financial_14b_dataset`） | **15 / 15（100%）** · 均耗时 `31.69s → 28.23s`（**-10.9%**）· SQL 均步数 `7.33 → 4.67`（**-36.4%**）· `judge_calls: 0` |

### 2. 切块策略与 Chunk Size 4 组消融实验

测试条件：本地 `BAAI/bge-small-zh-v1.5`（512 token 窗口），混合检索 16 道纯文档题（`eval_offline` 4 + 博金杯招股书 12），4 组均 `failed_files == 0`：

| 切块配置 | 总块数 | 均长（字） | `>480` 字占比 | 硬截断率 | Hit@1 / Hit@4 | MRR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `legacy_slide_400_60`（旧滑窗） | 1,376 | 445 | 0.0% | 90.77% | 81.25% | 0.81 |
| `recursive_400_60`（默认） | 1,378 | 425 | 0.0% | 83.96% | 87.50% | 0.88 |
| `recursive_600_90` | 923 | 623 | 99.0% | **81.91%** | **93.75%** | **0.94** |
| `recursive_800_120` | 695 | 817 | 98.7% | 84.03% | 87.50% | 0.88 |

> 同尺寸下从字符滑窗换为自然边界递归切块，Hit@1 直接提升 **+6.25 pp**；放宽至 `600/90` 达到召回峰值 `93.75%`；继续放宽到 `800/120` 后因超出本地 512-token 模型编码窗口而出现退化拐点。

### 3. FastLLM 快慢模型分流实测（同网关真实 API）

测试条件：主模型 `deepseek-ai/DeepSeek-V4.1-Flash`（参考单价 `[1.0, 4.0]` 元/M tokens）vs 轻量模型 `Qwen/Qwen2.5-7B-Instruct`（`[0.35, 0.35]` 元/M tokens），由 `evals/bench_perf_p0p1.py` 实测三条辅助链路：

| 辅助链路 | 主模型延迟 | 7B 快模型延迟 | 加速比 | 主模型质量 | 7B 快模型质量 |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **CRAG 查询改写**（P50） | 5,550.0 ms | **834.5 ms** | **6.6×** | 3 / 3 | **3 / 3** |
| **滚动摘要压缩** | 4,699.2 ms | **2,602.4 ms** | **1.8×** | 4 / 4 | 3 / 4（漏关键待办字样） |
| **长期记忆冲突消解**（P50） | 2,584.4 ms | 2,102.2 ms | 1.2× | **4 / 4** | 2 / 4（`NONE/DELETE` 误判为 `UPDATE`） |
| **三条链路百轮成本折算** | 0.2526 元 | **0.0300 元** | **-88.1%** | — | — |

### 4. 工程基础设施压测

| 优化项 | 测试脚本 | 优化前 | 优化后 | 提升幅度 |
| :--- | :--- | ---: | ---: | ---: |
| Chroma 稳态重扫（`mtime+size` 快扫） | `bench_perf_p2_ingest.py` | 7,903 ms | **31 ms** | **-99.6%** |
| DuckDB 稳态重扫（Manifest 快扫） | `bench_perf_p2_ingest.py` | 480 ms | **33 ms** | **-93.2%** |
| BM25 分词缓存温加载（`json.gz`） | `bench_perf_p2_ingest.py` | 861 ms | **86 ms** | **10.0×** |
| API Embedding 并发批处理（64 篇） | `bench_perf_p2_ingest.py` | 652 ms | **168 ms** | **3.88×** |
| Embedding 真实 API HTTP 连接池（P50） | `bench_perf_p0p1.py` | 2,062.8 ms | **594.3 ms** | **-71.2%** |
| 本机回环 HTTP 连接复用（20 次 P50） | `bench_perf_p0p1.py` | 782.7 ms | **0.62 ms** | TCP 复用率 **95%** |

---

## 关键工程权衡

系统里的每一项默认策略都基于实测数据而非经验拍脑袋：

1. **为什么默认切块仍保持 `400/60`，而不是直接设为峰值 `600/90`？**
   实测表明 `recursive_600_90` 召回最高，但在本地 `bge-small-zh-v1.5`（512 token 上限）下有 99% 的块超过 480 字安全线，存在尾部静默截断风险。因此默认留在 `400/60` 守护离线/便携包安全，同时开放 `.env` 与 `workspace.yaml` 参数覆写（云端 `bge-m3` 8192 token 场景可一键调大至 `600/90`，`CHUNK_PROFILE` 自动触发重切）。
2. **为什么默认未配置 `FAST_LLM_MODEL` 时静默复用主模型？**
   虽然 7B 模型可将辅助链路成本压低 **88.1%** 且在 CRAG 改写上 6.6× 提速无损，但在需要严格语义判别与 JSON 动作输出的记忆冲突消解上正确率仅 2/4。工程上拒绝“为了降本默默牺牲正确率”，采用零回归的显式按需启用策略，并在文档与基准中如实量化能力边界。
3. **为什么 SQL 护栏校验后返回原始 `cleaned_sql`，而不是 `sqlglot` 重写后的 SQL？**
   不同数据库方言对引号、日期字面量与中文列名的转义细微差异极大，AST 反序列化容易引入隐蔽语法偏差。护栏采用“AST 只做 Fail-closed 静态审计 + 放行原始去注释 SQL”的分离设计，兼顾零绕过与高方言兼容性。
4. **为什么异步压缩采用两阶段乐观快照 + CAS，而不是全程持锁？**
   压缩涉及数秒级 LLM 网络调用，若在 `thread_lock` 内执行会直接卡死同一用户的下一轮交互；改为“锁内快照 → 锁外生成 → 锁内 CAS 校验并先归档后删改”，既保证零阻塞又防止与挂起审批态（`interrupt`）或新到达消息产生竞态。

---

## 内置工具集（10 Tools）

编排层按用户联网开关动态向模型绑定工具说明（未开启联网时模型根本看不到联网工具定义）：

| 类别 | 工具名 | 说明 | 安全 / 治理机制 |
| :--- | :--- | :--- | :--- |
| **文档检索** | `search_knowledge_base` | 混合检索 + Rerank 精排，返回 `content_and_artifact` | Artifact 携带精排最高分供 CRAG 路由判定 |
| **结构化 SQL** | `list_data_tables` | 列出本地 DuckDB 与外部只读库可见表及字段类型 | 单次反射、ACL 过滤、窄命中同源兜底提示 |
| **结构化 SQL** | `describe_table` | 查看单表或批量查看 ≤5 张表精确列型与样例行 | 复用外部连接与 Inspector、逐表独立 ACL |
| **结构化 SQL** | `query_data_table` | 执行只读分析 SQL 并返回 Markdown 表格 | 5 道 AST Fail-closed 护栏 + 限 50 行 + 超时 |
| **长期记忆** | `remember_user_fact` | 写入个人事实/偏好，自动语义冲突消解 | `InjectedState("user_id")` 多租户物理隔离 |
| **长期记忆** | `recall_user_facts` | 按语义召回当前用户的长期记忆 | 距离上限过滤（宁缺毋滥） |
| **长期记忆** | `clear_my_memories` | 清空当前用户的全部长期记忆 | LangGraph `interrupt()` 强制人工审批 |
| **文档导出** | `export_document_tool` | 将结构化 Markdown 导出为 `.docx` / `.pdf` / `.md` | 跨平台自动探测中文字体、按用户目录隔离 |
| **受控联网** | `web_search_tool` | 公网关键词检索（动态绑定） | 需用户限时开启，模型无权自启 |
| **受控联网** | `fetch_webpage_tool` | 抓取公网网页正文（动态绑定） | 内置 SSRF 与私网/回环 IP 拦截 |

---

## 快速开始

### 环境要求
- Python `3.10+`
- 任意 OpenAI 兼容协议的大模型 API Key（DeepSeek / SiliconFlow / OpenAI 等）

### 1. 安装依赖

```bash
git clone https://github.com/sasaku-s/TestAgent.git
cd TestAgent

# 轻量核心依赖（推荐：API 模式下零 PyTorch，体积约 250~350MB）
pip install -r requirements.txt

# 可选：仅当 EMBED_PROVIDER=local 或 RERANK_PROVIDER=local 离线推理时安装
pip install -r requirements-local.txt
```

### 2. 配置环境与工作区

```bash
cp .env.example .env
cp workspace.example.yaml workspace.yaml   # 可选，不建时自动回退内置默认配置
```

编辑 `.env` 填入至少 `LLM_API_KEY`（若采用轻量 API 模式，同步设置 `EMBED_PROVIDER=api`、`RERANK_PROVIDER=api` 及对应接口 Key；也可按需在 `workspace.yaml` 中配置 `docs_dirs`、`chunking` 与只读 `databases`）。

### 3. 启动运行

```bash
# 启动前环境预检（自动校验依赖、密钥与配置合法性）
python -m core.preflight

# 方式一：Streamlit 可视化 Web 控制台（推荐）
streamlit run web_ui.py

# 方式二：命令行交互模式（支持 --config 切换独立知识库档案）
python main.py
python main.py --config ./workspace.yaml
```

**CLI 快捷命令**：`/user <name>` 切换多租户身份 · `/web on [分钟]` / `/web off` 控制限时联网 · `/sync` 手动增量同步 · `/quit` 退出。

<details>
<summary><b>复现全量单测与自动化评测命令</b></summary>

```bash
# 1. 全量 158 项单元测试（纯确定性，无外部 API 依赖）
python -m unittest discover -s tests -v

# 2. 离线确定性评测（脏表清洗 + 10 恶意/4 合法 SQL 护栏 + 混合检索）
python evals/eval_offline.py --env-file ./.env

# 3. 端到端多源评测（12 题）
python evals/eval_e2e.py --env-file ./.env

# 4. 切块策略 4 组对照（支持断点续跑与单组落盘）
EMBED_PROVIDER=local RERANK_PROVIDER=local python evals/bench_chunk_size.py --env-file ./.env

# 5. FastLLM 三链路与 HTTP 连接池实测
python evals/bench_perf_p0p1.py --env-file ./.env --fast-model Qwen/Qwen2.5-7B-Instruct

# 6. P2 入库与冷启动性能压测
python evals/bench_perf_p2_ingest.py
```

</details>

---

## 容器化与绿色便携部署

项目内置两条独立生产交付路线，均集成启动前预检（`core.preflight`）与 Windows SOCKS 代理环境变量防冲突清理：

| 部署方式 | 适用场景 | 核心特性 | 详细文档 |
| :--- | :--- | :--- | :--- |
| **Docker + Compose** | Linux / 服务器团队共享部署 | 镜像无状态、`docs/` `data/` `models/` 全挂载分离、内置中文字体与健康检查、支持构建参数按需装 DB 驱动或本地模型 | [deploy_docker/README.md](deploy_docker/README.md) |
| **Windows 绿色便携包** | 业务人员 / 无 Python 环境开箱即用 | 基于官方 Python 3.12 Embeddable Package 构建免安装 `.zip`（避免 PyInstaller 解压慢与杀毒误报），首次缺 `.env` 自动弹记事本，探活 `/_stcore/health` 后自动拉起浏览器 | [deploy_windows_portable/README.md](deploy_windows_portable/README.md) |

---

## 项目结构

```text
TestAgent/
├── agent.py                        # LangGraph 状态机编排、CRAG 批内路由、异步 CAS 压缩、流式生产入口
├── config.py                       # 分层配置中心（ENV > .env > workspace.yaml > 默认）与路径物理隔离
├── main.py / web_ui.py             # CLI 交互入口与 Streamlit 多租户可视化控制台
├── launcher.py                     # Windows 绿色包统一启动器（预检 + 健康探活弹浏览器）
├── prompts/system_default.txt      # 通用系统提示词（双轨检索与 SQL 作业纪律）
├── core/
│   ├── storage/                    # DocumentStore / MemoryStore 协议抽象、Chroma 递归切块与 BM25 热切换
│   ├── tabular/                    # DuckDB 脏表清洗引擎、外部只读库管理器、5 道 sqlglot AST 护栏
│   ├── checkpoint_sqlite.py        # 线程隔离 SQLite WAL 连接池与 ThreadSafeSqliteSaver
│   ├── compression.py              # 滚动摘要压缩、原文归档与 Observation Masking
│   ├── embedder.py / reranker.py   # Local / API 可插拔向量化（受控并发重试）与精排
│   ├── file_manifest.py            # 两阶段 mtime+size 快扫与原子写入 Manifest
│   ├── http_client.py              # 线程安全共享 httpx.Client 连接池
│   ├── loaders.py / exporter.py    # 多格式解析（md/txt/pdf/docx）与导出（docx/pdf/md）
│   ├── webswitch.py / webtools.py  # 限时联网状态管理与防 SSRF 网页抓取
│   └── preflight.py                # 启动前依赖与配置体检
├── tools/                          # 领域工具封装（knowledge / sql / memory / export / web）
├── assets/                         # README 演示截图与可视化素材
├── evals/                          # 隔离评测沙盒（offline / e2e / bs_subset / 切块与性能基准）
├── tests/                          # 158 项确定性单元测试（8 个测试模块）
├── deploy_docker/                  # Dockerfile、Compose 编排与容器工作区模板
└── deploy_windows_portable/        # Python Embeddable 一键构建脚本与启动模板
```

---

<div align="center">
<sub>Built with Python, LangGraph, DuckDB & Chroma · All benchmarks reproducible via <code>evals/</code> & <code>tests/</code></sub>
</div>
