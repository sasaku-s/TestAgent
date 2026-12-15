# TestAgent 架构深挖：给 RAG Agent 装上一条只读 SQL 轨道

> 对应仓库：[sasaku-s/TestAgent](https://github.com/sasaku-s/TestAgent)（MIT License）
> 文中所有评测数字均来自仓库 `tests/` 与 `evals/` 的可复现实验，或对应源码常量。

## 一、为什么纯 RAG 不够

设想一个施工项目部的资料室。这里的资料有三种形态：

- **制度文件**：采购管理办法、安全规范、付款条款，散落在 PDF / Word / Markdown 里；
- **业务台账**：设备清单、项目台账，躺在格式各异的 Excel / CSV 里，而且通常很脏；
- **外部业务库**：ERP 里的合同表，只允许读，不允许写。

真实问题很少只落在单一介质上。比如「哪些采购超过了需要总工审批的门槛？」——审批门槛在制度文档里，采购金额在台账里，合同总额可能在外部库里。一次判断横跨三种数据源。

只用向量 RAG 会碰到两个硬伤：把表格塞进向量库，遇到 `SUM` / `GROUP BY` 这类聚合计算容易幻觉；而直接把 LLM 接到数据库上，又要面对 `DROP TABLE`、`read_csv_auto('.env')`、越权读表这类风险。

**TestAgent** 的思路是分轨处理：文档走语义检索找规则，表格走 DuckDB 做精确计算，外部库走只读连接，模型只能在护栏内行动（只读、限行、限时、可审计）。下面从「轨道 A 文档检索 → 轨道 B 只读 SQL → 上下文与并发 → 评测与边界」四部分拆开讲。

---

## 二、全景：四个节点、十条工具、两条轨道

![TestAgent 系统架构](../../assets/architecture.png)

整个编排是一张很小的 LangGraph 状态图：

```mermaid
flowchart LR
    S((START)) --> C["compress<br/>超硬上限才同步熔断"]
    C --> M["model<br/>Prompt 分层缓存<br/>动态绑定工具"]
    M -->|"有 tool_calls"| T["tools<br/>10 个工具"]
    M -->|"回答就绪"| E((END))
    T --> R{"route_after_tools<br/>整批结果汇总判定"}
    R -->|"kb_good 或 sql_success"| M
    R -->|"kb_bad 且未重试过"| W["rewrite<br/>fast_llm 关键词改写"]
    W --> M
    R -->|"其他"| M
```

四个节点、十条工具：

| 类别 | 工具 |
| :--- | :--- |
| 文档检索 | `search_knowledge_base` |
| 结构化 SQL | `list_data_tables` · `describe_table` · `query_data_table` |
| 长期记忆 | `remember_user_fact` · `recall_user_facts` · `clear_my_memories` |
| 文档导出 | `export_document_tool` |
| 受控联网 | `web_search_tool` · `fetch_webpage_tool`（仅用户限时开启时绑定） |

两个值得先说的设计取舍：

**保留单 Agent，而不是拆成多个专家 Agent。** 跨源问题是常态而非例外——「先查文档拿规则，再查表拿数据」如果拆成两个 Agent，每一步都要多做一次交接、序列化上下文、处理部分失败。而「工具太多污染上下文」的问题，已经被**动态工具绑定**解决了：联网关着的时候，`llm_core` 的 Schema 里根本不存在联网工具，模型连「要不要联网」这个决策都做不了。单 Agent 绕圈的风险则由 `CRAG_MAX_RETRIES=1`、`RECURSION_LIMIT=24` 和工具异常回传兜底。

**多租户身份由后端注入。** 所有记忆、联网、导出类工具都通过 LangGraph 的 `InjectedState("user_id")` 获取服务端可信身份，这个参数不在模型可见的 JSON Schema 里，模型无法伪造或跨租户读写。

---

## 三、轨道 A：文档检索的几个克制设计

### 3.1 切块不按固定长度硬切

固定字符滑窗会把一句话、一张 Markdown 表格从中间截断。TestAgent 的 `_recursive_split` 按「段落 → 换行 → 句末标点 → 子句标点 → 字符兜底」逐层下沉，并显式保护 `48,388.22` 这类小数不被拆开。Markdown 表格尽量整表保留；超长表按行切分，并自动给每一段续接表头。每个块前会拼上 `《标题》· 小节`，既给出处，也参与 BM25 词频。

切块参数支持 `环境变量 > .env > workspace.yaml > 默认值` 分层覆写，默认 `CHUNK_SIZE=400`、`CHUNK_OVERLAP=60`、`MIN_CHUNK_CHARS=20`。参数指纹会写进元数据 `CHUNK_PROFILE = r1:{size}:{overlap}:{min}`，参数一变，`sync()` 会自动全量重切并清理尾块；参数没变则按哈希快速跳过。

切块尺寸不是拍脑袋定的。仓库用本地 `BAAI/bge-small-zh-v1.5`（512 token 窗口）在 16 道纯文档题上做了四组消融：

| 切块配置 | 总块数 | 均长（字） | `>480` 字占比 | 硬截断率 | Hit@1 | MRR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `legacy_slide_400_60`（旧滑窗） | 1,376 | 445 | 0.0% | 90.77% | 81.25% | 0.81 |
| `recursive_400_60`（默认） | 1,378 | 425 | 0.0% | 83.96% | 87.50% | 0.88 |
| `recursive_600_90` | 923 | 623 | 99.0% | 81.91% | **93.75%** | **0.94** |
| `recursive_800_120` | 695 | 817 | 98.7% | 84.03% | 87.50% | 0.88 |

同样 400 字，从字符滑窗换成自然边界递归切块，Hit@1 提升 6.25 个百分点；放宽到 600/90 召回最高，但 99% 的块超过 480 字安全线，对 512 token 的本地模型存在尾部静默截断风险。所以**默认值仍留在 400/60**，把 600/90 留给 8192 token 的云端 `bge-m3` 场景按需覆写——这是一个「峰值指标不等于默认配置」的例子。

### 3.2 双路召回 + RRF + 精排，但允许短路

检索链路是：

1. **BM25**（`jieba.lcut_for_search`）与 **Chroma 向量**各召回前 `HYBRID_RECALL_K=20` 条，向量路设余弦距离上限 `KB_MAX_DISTANCE=0.70`；
2. 用 **RRF** 按名次融合：`score += 1 / (60 + rank)`。只看名次、不看原始分数，免归一化、对两路分数量纲不敏感；
3. 取前 `RERANK_CANDIDATES=12` 条送精排，最终留 `KB_TOP_K=4` 条；
4. 单来源最多先占 2 条，避免一篇文档霸占全部名额；对前 2 条命中做前后各扩 1 块，解决关键结论被切在边界的问题。

还有一个**高置信度短路**：如果 BM25 榜首与向量榜首是同一个 chunk，就跳过精排直接返回。代价是可能漏掉「两路都错」的情况，这一点在第六节边界里会展开。

### 3.3 CRAG：只改问一次，而且按「整批结果」判断

CRAG 式自纠错在这里被做得很克制：

- **判定按整批工具结果汇总**。一轮对话里模型可能并行调用知识库和 SQL。`route_after_tools` 会收集末尾连续的一批 `ToolMessage`：只要任一知识库检索高分/短路命中，**或**任一 SQL 工具成功返回（`query_data_table` 返回以「查询结果（」开头、`describe_table` 含「▶ 数据源：」、`list_data_tables` 以 `"- ["` 开头），就直接回模型——避免跨源提问里「SQL 已查到答案，却因为文档低分触发改写空转」。
- **只有整批既无高分检索又无 SQL 成功**，且有低分检索时，才去 `rewrite`：让 `fast_llm` 把问题改写成 2~4 个更精准的关键词，补搜一次。`CRAG_MAX_RETRIES=1` 锁死只改一次，之后无论结果如何都回模型，由模型决定回答还是承认查不到。
- 关键阈值：`CRAG_MIN_SCORE=0.30`（精排最高分低于它判「可能搜偏」）；没有精排分时用 RRF 兜底阈值 `0.015` 判断空召回；图级 `RECURSION_LIMIT=24` 防止绕圈。

这套设计的立场是：**纠错可以，死循环不行；搜不到就承认搜不到，而不是编。**

---

## 四、轨道 B：让模型碰表，但只准「看」

### 4.1 先把脏账本洗干净

现实里的台账长这样：第一行是「××项目特种设备补采台账」的合并大标题，第二行才是真表头，最后一行是「合计 20000」。直接聚合，20000 会变成 40000。入库前需要三步清洗（`core/tabular/duckdb_store.py`）：

1. **表头探测**：在前 10 行里找「非空列数 ≥ max(2, 最大宽度×0.6) 且不全为纯数字」的第一行作为真表头，上方的大标题收进 `title_note`；
2. **列清洗**：去掉全空列、重名列自动重命名；
3. **合计剥离**：从末尾最多剥 3 行首列命中 `合计 / 总计 / 小计 / total / grand total / subtotal` 的汇总行。

类型推断有一条硬规矩：如果某列出现 `^0\d+$` 这种带前导零的编码（如 `0012`），**整列保持字符串**，绝不转成数字 12。其余列才去掉 `¥￥$ ,` 和空白后尝试数值化，非空解析率 ≥ 0.85 时转 `int64` / `float64`。0.85 是一个明确的取舍：最多 15% 的脏格子会被静默变成 `NULL`，所以它应当配套告警一起看（这也是后续要补的点）。

清洗后的每张表写入本地 DuckDB，并生成一张**表名片**（`table://<table_name>`）：包含来源文件、行数、字段名与类型、前 3 行样例和调用提示，注入向量库。这样「各部门采购总金额」这种自然语言问题，会先在语义空间命中表名片，模型才知道该去查哪张表，而不是盲猜表名。

### 4.2 五道 Fail-closed SQL 护栏

SQL 的安全不能靠 Prompt 里写一句「你只能只读」。`core/tabular/sql_guard.py` 用五道确定性检查，任何一道不过就直接拒绝：

1. **词法状态机**：先剥离注释，再生成三份视图——去注释的 `cleaned_sql`、掩码单引号字面量的 `no_str_sql`、连双引号/反引号标识符也掩码的 `struct_sql`。首关键字只允许 `SELECT` / `WITH`，禁止分号多语句拼接。
2. **正则快筛**：在 `struct_sql` 上拦截 27 个写操作/系统关键词（避免误杀 `update_log` 这类表名与 `REPLACE(` 函数）；在 `no_str_sql` 上拦截 23 个文件/环境读取函数（字符串里的 `read_csv` 只是数据，不是调用）；并拦截 `FROM ''` / `JOIN ''` 这类字符串字面量直接当表源的写法。
3. **`sqlglot` AST 白名单（Fail-closed）**：解析失败即拒绝；只允许单条语句，根节点仅限 `Select` / `Union` / `Intersect` / `Except`；禁止 `SELECT ... INTO` 与 `FOR UPDATE`。这一步能挡住正则很难写对的 `WITH x AS (DELETE ...) SELECT * FROM x`。同时会对掩码后的 SQL 二次解析，捕获隐式空名表节点。
4. **作用域与表级 ACL**：处理 `WITH` / `WITH RECURSIVE` 的词法作用域，显式防御「同名 CTE 遮蔽真实表」（带 schema 前缀的不豁免）；拒绝路径字符、表值函数、系统 schema（`information_schema` / `pg_catalog` 等）、系统表（`_table_catalog` / `sqlite_master` 等）与 `duckdb_` / `pragma_` / `sqlite_` 前缀；最后执行 `deny_tables` 优先于 `allow_tables` 的表级 ACL。
5. **函数 AST 黑名单**：遍历函数节点，拒绝 `duckdb_` / `pragma_` / `sqlite_` / `pg_read_` / `pg_ls_` / `pg_stat_` 前缀，并禁止非子查询的 `LATERAL`。

校验通过后返回的是**去注释的原始 SQL**，而不是 AST 重写后的 SQL。原因很实际：不同方言对引号、日期字面量与中文列名的转义差异很大，AST 反序列化容易引入隐蔽偏差；让 AST 只做静态审计，放行原始去注释语句，兼顾零绕过与方言兼容性。

护栏之外还有引擎级兜底：

- 本地 DuckDB 查询用 `read_only=True` 打开连接，并执行 `SET enable_external_access = false` 切断文件/扩展访问；`fetchmany(max_rows + 1)` 判断截断，硬上限 `SQL_MAX_ROWS=50`，超时 `SQL_TIMEOUT_SECONDS=10`；
- 外部库：SQLite 用 URI `mode=ro`；PostgreSQL 在连接参数里设 `statement_timeout=10000`；MySQL 设 `read_timeout=10`；执行时还会尝试事务级只读（`PRAGMA query_only = ON` / `SET TRANSACTION READ ONLY`）并在取数后强制 `rollback()`。

离线评测里，10 条恶意样本全部拦截（`DROP` / `DELETE`、多语句注入、`read_csv_auto('.env')`、`ATTACH`、查 `_table_catalog`、deny 表、逗号隐式连接绕 ACL、`information_schema` 探测、路径字面量直读），4 条包含 `'UPDATE'` 字面量 / `WITH` / 允许表 / `UNION` 的正常查询**零误杀**。拦截率靠收紧规则就能做到，**零误杀**才说明边界想清楚了。

### 4.3 跨源不 JOIN，是故意的

TestAgent 不支持一条 SQL 跨本地台账与外部库 JOIN。模型必须分两次查，再在上下文里做对比。这看起来像「做不到」，其实是主动权衡：跨库 JOIN 等于让一个库的账号去读另一个库的数据，两个库各自的 ACL 会立即失效。代价是延迟——跨源对比题要多一轮 `describe` + 查询往返——但这是**用延迟换权限边界**。

### 4.4 让 SQL 少走几步

为了让模型少做无意义的往返：`list_data_tables` 一次反射就展示字段类型并提供窄命中兜底提示；`describe_table` 支持一次批量查 ≤5 张表（复用外部库连接与 Inspector，逐表独立 ACL）；配合系统提示词里的 SQL 作业纪律，在一个公开金融问答子集（6 SQL + 5 长文档 + 2 超纲 + 2 安全红队，共 15 题）上，平均工具步数从 **7.33 降到 4.67（-36.4%）**，端到端平均耗时从 **31.69s 降到 28.23s（-10.9%）**，15/15 通过。

---

## 五、把慢操作移出请求路径：上下文与并发

### 5.1 两阶段乐观快照异步压缩

当历史消息超过 `COMPRESS_TRIGGER_CHARS=12000` 字时需要压缩成滚动摘要。摘要是 LLM 往返，天然秒级；如果放在图内同步做，用户会在最不该等的地方等——下一轮提问被摘要阻塞。

于是这里用了「两阶段乐观快照」：

1. **阶段 0（锁内快照）**：回合回答结束、仍持 `thread_lock` 时，检查非挂起态、超阈值、可切分、所有消息都有 `id`、该线程没有在途压缩任务；拍下待压缩消息的 id 列表 `snapshot_ids`、当前 `summary` 基准与归档目录，把任务投递到 `max_workers=2` 的后台线程池，**立刻返回本轮回答**。
2. **阶段 1（锁外摘要）**：后台线程调用 `fast_llm` 生成新摘要。
3. **阶段 2（锁内 CAS 提交）**：重新拿锁，依次校验四项——当前不是挂起态、`summary` 没漂移、消息头部 id 与快照完全一致、尾消息是无 `tool_calls` 的 `AIMessage`。全部通过后，**先把原文归档写入磁盘，再 `update_state` 提交新摘要并用 `RemoveMessage` 删掉旧消息**；任何一项校验或归档失败，直接放弃本次压缩，原始消息零丢失。

超过 `COMPRESS_HARD_SYNC_CHARS=30000` 字时，由图内的 `compress` 节点做同步硬熔断兜底，避免后台压缩永远追不上上下文增长。

细节上踩过的坑是 `as_node`：图里有一条无条件边 `compress -> model`，如果 `update_state` 用 `as_node="compress"`，`state.next` 会被污染成 `('model',)`，后续所有 `bool(state.next)` 的挂起判断都会失真。用 `as_node="model"` 配合尾消息守卫，才能让 `tools_condition` 稳定路由到 `END`、让 `state.next == ()`。

### 5.2 两个容易混淆的「压缩」

- **滚动摘要压缩**：真的修改 state，删旧消息、写入 summary，解决「窗口装不下」；
- **Observation Masking**：只在拼装 Prompt 的视图层做（`mask_old_tool_messages`），把最后一条用户消息之前、长度 ≥ 300 字的旧 `ToolMessage` 替换成占位文本，**不改 state**。它解决的是「模型每轮背着几千字旧检索原文」的注意力浪费，而不是容量问题。

Prompt 分层也配合了缓存：静态 `BASE_SYSTEM_PROMPT` 严格居首，低频 `<runtime_context>` 紧随其后，CRAG 注记在视图层浅拷贝挂载到检索 `ToolMessage` 上，保持前缀稳定。

### 5.3 并发与增量同步

- **线程隔离 Checkpointer**：`ThreadLocalSqlitePool` + `ThreadSafeSqliteSaver` 为每个线程分配独立 SQLite 连接（WAL + `busy_timeout`），支撑多用户并发与后台压缩安全写库，`atexit` 排空在途任务。
- **两阶段 Manifest 原子增量同步**：用 `mtime_ns + size` 快扫，只有文件成功入库后才提交哈希，失败不会污染旧索引、下次还能重试。
- **无锁读**：Chroma 存储层拆成 `_client / _sync / _bm25` 三把锁；一次检索固定使用同一代不可变 BM25 快照，同步尾段原子热切换。

实测的工程收益（`evals/bench_perf_p2_ingest.py` 等）：

| 优化项 | 优化前 | 优化后 | 提升 |
| :--- | ---: | ---: | ---: |
| Chroma 稳态重扫（`mtime+size` 快扫） | 7,903 ms | **31 ms** | -99.6% |
| DuckDB 稳态重扫（Manifest 快扫） | 480 ms | **33 ms** | -93.2% |
| BM25 分词缓存温加载（`json.gz`） | 861 ms | **86 ms** | 10.0× |
| API Embedding 并发批处理（64 篇） | 652 ms | **168 ms** | 3.88× |
| Embedding HTTP 连接池（P50） | 2,062.8 ms | **594.3 ms** | -71.2% |
| 本机回环 HTTP 连接复用（20 次 P50） | 782.7 ms | **0.62 ms** | TCP 复用率 95% |

### 5.4 FastLLM：不为了省钱默默降质

把辅助链路切到更便宜的 7B 模型，实测结果并不是「全都换就完了」：

| 辅助链路 | 主模型延迟 | 7B 快模型延迟 | 加速 | 主模型质量 | 7B 质量 |
| :--- | ---: | ---: | ---: | :---: | :---: |
| CRAG 查询改写（P50） | 5,550.0 ms | **834.5 ms** | **6.6×** | 3/3 | **3/3** |
| 滚动摘要压缩 | 4,699.2 ms | **2,602.4 ms** | 1.8× | 4/4 | 3/4（漏关键待办字样） |
| 长期记忆冲突消解（P50） | 2,584.4 ms | 2,102.2 ms | 1.2× | **4/4** | 2/4（`NONE/DELETE` 误判为 `UPDATE`） |
| 三条链路百轮成本折算 | 0.2526 元 | **0.0300 元** | **-88.1%** | — | — |

结论是：**CRAG 改写**提速 6.6× 且质量无损，适合走快模型；**摘要压缩**与**记忆冲突消解**（JSON 动作判别）快模型会掉正确率，所以默认不配置 `FAST_LLM_MODEL` 时静默复用主模型，想用 7B 必须显式启用。不为了降本默默牺牲正确率。

---

## 六、诚实边界：数字好看，但别读过头

上面的成绩单里，有几个必须主动说清楚的边界：

**1. 离线检索 6/6 都走了高置信度短路，精排与 CRAG 阈值没有真正上场。**
离线语料只有 4 个文件切成 8 块，两路召回很容易撞到同一个块，结果 6 条记录全部 `reranked: false`。能证明的是「BM25 + 向量 + RRF」有效；**不能**证明精排质量，也**不能**证明 `CRAG_MIN_SCORE=0.30` 的阈值判断准确——因为 `short_circuited=True` 会让 `route_after_tools` 直接判 `kb_good=True`，绕过阈值检查。下一步应补一组强制 `use_rerank=True` 的离线用例并记录真实精排比例。

**2. 流式 token 统计在部分网关下会失真。**
测试中某 OpenAI 兼容网关在每个流式 chunk 都附带累计 usage，而 `AIMessageChunk.__add__` 是逐片相加，导致单轮 `input_tokens` 被放大成七位数。这份日志的相对比例可参考，**绝对值不能用来算钱**。修复方向是只取末片快照或忽略 chunk 级 usage。

**3. MySQL 的事务级只读可能静默退化。**
SQLAlchemy 2.0 的 `engine.connect()` 语义是「连接即自动开启事务」，MySQL 在事务已开启时执行 `SET TRANSACTION READ ONLY` 会报错（1568），当前代码用 `except Exception: pass` 吞掉了。也就是说 MySQL 场景下这一层防线可能不生效，只剩上游 AST 护栏和只读账号兜底。应改成 fail-closed 或在会话级设置只读。

**4. 长期记忆的 `UPDATE` 不是原子操作。**
`remember_smart` 里的 `UPDATE` 目前是「先删旧记忆，再写新记忆」，而写入需要先走 embedding 网络调用；网络抖动时可能旧记忆已删、新记忆未落盘。正确顺序是先算向量、先 upsert 新的、确认成功再删旧的。

**5. 评测尺子本身也有盲区。**
端到端判分器目前只检查「该调的调了没有」，不罚「不该调的调了」：有一道纯文档题模型额外调了一次 `list_data_tables` 仍然满分。另外还有几处已识别的小问题：`webswitch` 使用固定 `.tmp` 文件存在并发写竞争；联网 URL 校验与建连之间存在 DNS Rebinding 的 TOCTOU 窗口（触发前提是用户显式开启联网并主动访问恶意域名）；DuckDB 0.85 解析阈值可能静默把至多 15% 的异常值转成 `NULL`；外部大库场景 `list_tables` 的反射与全表 `COUNT(*)` 存在 N+1 开销。

如果要排下一步，顺序应该是：**P0 止血与校准尺子 → P1 并发与回归测试 → P2 纵深安全与大库扩展**。尺子不准的时候优化一堆东西，只会得到无法验收的自我安慰。

---

## 七、怎么自己跑

```bash
git clone https://github.com/sasaku-s/TestAgent.git
cd TestAgent

# 轻量 API 模式（零 PyTorch）
pip install -r requirements.txt
cp .env.example .env        # 填入 LLM_API_KEY 等
python -m core.preflight    # 启动前环境预检

# Web 控制台 / CLI
streamlit run web_ui.py
python main.py

# 全量确定性单测（无需外部 API）
python -m unittest discover -s tests -v     # 158 / 158 OK

# 离线确定性评测：脏表清洗 + SQL 护栏 + 混合检索
python evals/eval_offline.py --env-file ./.env
# 端到端多源评测（12 题）
python evals/eval_e2e.py --env-file ./.env
```

评测成绩汇总：

| 套件 | 结果 |
| :--- | :--- |
| 全量单元测试 | **158 / 158 OK**（约 16.3s） |
| 离线确定性评测 | 脏表清洗 **5/5** · 攻击拦截 **10/10** · 正常查询 **0/4 误杀** · Hit@4 **100%** / MRR **1.0** |
| 多源端到端评测 | **12 / 12（100%）** · 路由 / 事实 / 安全均 100% · 均耗时 **18.26s** |
| 公开金融问答子集 | **15 / 15（100%）** · 均耗时 **-10.9%** · SQL 均步数 **-36.4%** |

---

## 八、写在最后

如果只留四条设计原则，大概是：

1. **确定性护栏放在模型外面**：SQL 安全靠状态机 + AST + 引擎层，不靠 Prompt 祈祷；
2. **先量再调，默认值不等于峰值**：切块默认 400/60、快慢模型分流默认关闭，都是数据决定；
3. **Fail-closed 与原文零丢失**：校验失败就拒绝，压缩失败就放弃，归档先于提交；
4. **数字要经得起追问**：拦截率之外还要报误杀率，通过率之外还要说清哪些能力其实没被考到。

仓库持续欢迎 issue 与 PR：<https://github.com/sasaku-s/TestAgent>
