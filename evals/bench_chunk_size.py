"""
【切块策略真实检索对比基准 evals/bench_chunk_size.py】
在独立 Worktree 中对比四组切块配置的真实混合检索质量（Chroma + BM25 + Rerank 全流程）：
  1. legacy_slide @ 400/60   （改造前基线：字符下标硬滑窗）
  2. recursive   @ 400/60
  3. recursive   @ 600/90
  4. recursive   @ 800/120

语料（只读）= eval_offline 制度文档与台账（evals/fixtures/docs + generated docs）
           + 博金杯 3 份招股书（evals/datasets/bs_financial/docs_subset）。
每组配置使用独立临时 chroma_dir，四组共用同一确定性真实问题集：
  A. eval_offline 检索题 4 道（纯文档题，移出表结构名片对照项）
  B. eval_bs_subset 招股书题 BS_D1~BS_D5（5 道）
  C. 招股书跨段条款/细粒度补充题 7 道
判定口径：Top-4 命中块满足「来源文档匹配 + 合并内容覆盖全部预期关键词组之一」，
     Hit@1 / Hit@4 / MRR 按首个命中块排名计。另报告句中硬截断率、>480字占比、总块数、切块与同步耗时。

用法（必须带 --env-file 指定 BGE/Rerank API 配置；在 Worktree 内运行，主仓库零写入）：
    python evals/bench_chunk_size.py --env-file D:/AntigravityWorkSpace/AgentStudy/TestAgent/.env

输出：evals/results/bench_chunk_size_<时间戳>.json
"""

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EVALS_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

SEED = 42
LOCAL_MODEL_SAFE_CHUNK_CHARS = 480  # bge-small-zh-v1.5 512 token 上限的保守预警线

CONFIGS = [
    ("legacy_slide_400_60", 400, 60, "legacy"),
    ("recursive_400_60", 400, 60, "recursive"),
    ("recursive_600_90", 600, 90, "recursive"),
    ("recursive_800_120", 800, 120, "recursive"),
]

# 招股书文件（哈希名）对应关系：南岭民爆 / 立立电子 / 健帆生物
BS_DOCS = Path("evals/datasets/bs_financial/docs_subset")
DOC_NANLING = "96b461d6c6670928f7dc36f0c947e0c18340d5e2.txt"
DOC_LILI = "42518828d97dd45ac34dc34a5814d18c1ebe9a83.txt"
DOC_JIANFAN = "6c93724343cef6b9da70d51daa739e8a1c607a22.txt"

# ------------------- 确定性真实问题集 -------------------
# (query, 目标文档匹配子串, 预期关键词组 [[组1词A, 组1词B], [组2...]]，命中块合并内容须每组至少命中一词)
QUERIES: list[tuple[str, str, list[list[str]]]] = [
    # A. eval_offline 检索题（纯文档题，移出 table:// 对照题以避免 TABULAR_ENABLED=False 必挂）
    ("单笔采购多少钱以上必须由总工程师书面审批？", "procurement_policy.md", [["总工程师"]]),
    ("大宗材料验收合格收到发票后多少天内付款，付多少比例？", "procurement_policy.md", [["90", "付款", "%"]]),
    ("高处作业基准面多少米以上必须佩戴五点式安全带？", "site_safety_spec.md", [["5", "五点式", "米"]]),
    ("施工现场临时用电应执行什么接零保护系统？", "site_safety_spec.md", [["TN-S", "接零", "三相五线"]]),
    # B. eval_bs_subset 招股书文档题 BS_D1~BS_D5
    ("湖南南岭民用爆破器材股份有限公司的控股股东是谁？", DOC_NANLING, [["南岭化工厂"]]),
    ("湖南南岭民用爆破器材股份有限公司技术中心现有多少研发人员？其中高级职称和中级职称各多少人？", DOC_NANLING, [["38"], ["6"], ["18"]]),
    ("宁波立立电子股份有限公司本次发行多少股？", DOC_LILI, [["2600", "2,600"]]),
    ("珠海健帆生物科技股份有限公司的首席科学家是谁？", DOC_JIANFAN, [["俞耀庭"]]),
    ("珠海健帆生物科技股份有限公司的核心技术产品有哪些？", DOC_JIANFAN, [["血液灌流器"]]),
    # C. 招股书跨段条款 / 表格细粒度补充题
    ("宁波立立电子股份有限公司发行后的总股本是多少万股？", DOC_LILI, [["10,308", "10308"]]),
    ("湖南南岭民用爆破器材股份有限公司本次发行的股数是多少万股？", DOC_NANLING, [["1500", "1,500"]]),
    ("湖南南岭民爆截至2005年12月31日的公司总资产是多少万元？", DOC_NANLING, [["18447.07", "18447"]]),
    ("立立电子6英寸硅抛光片募集资金项目的设计生产能力是年新增多少万片？", DOC_LILI, [["300万片", "300 万片"]]),
    ("立立电子8英寸硅抛光片募集资金项目年新增设计产能是多少万片？", DOC_LILI, [["60万片", "60 万片"]]),
    ("珠海健帆生物科技股份有限公司的注册地址在哪里？", DOC_JIANFAN, [["科技六路98", "科技六路 98", "98号", "98 号"]]),
    ("民爆行业“十一五”规划提出培育一批什么规模的优势炸药生产企业？", DOC_NANLING, [["十万吨级"]]),
]


def legacy_slide_split(text: str, size: int, overlap: int, min_chars: int) -> list[str]:
    """改造前基线：按字符下标硬滑窗（与旧版 _slide_split 完全一致）。"""
    if len(text) <= size:
        return [text]
    pieces = []
    step = max(1, size - overlap)
    for start in range(0, len(text), step):
        piece = text[start : start + size].strip()
        if len(piece) >= min_chars:
            pieces.append(piece)
        if start + size >= len(text):
            break
    return pieces


def _is_hard_truncated(body: str) -> bool:
    """句中硬截断判据：文本块不以句末/边界标点收尾（表格块除外）。"""
    s = body.rstrip()
    if not s or s.lstrip().startswith("|"):
        return False
    return s[-1] not in "。！？；…\"'\n）】」』》.!?;"


def run_config(name: str, size: int, overlap: int, mode: str, out_dir: Path) -> dict:
    """用 monkeypatch 切换切块实现后，跑真实混检（Chroma + BM25 + Rerank）并评估。"""
    import config  # noqa: F401
    import core.storage.chroma_kb as chroma_kb

    chroma_dir = out_dir / f"chroma_{name}"
    store = chroma_kb.ChromaDocumentStore(chroma_dir=chroma_dir)

    # 备份生产切块函数并在本配置内替换
    original_slide = chroma_kb._slide_split
    if mode == "legacy":
        chroma_kb._slide_split = lambda text, size=400, overlap=60: legacy_slide_split(text, size, overlap, 20)
    else:
        chroma_kb._slide_split = lambda text: chroma_kb._recursive_split(text, size, overlap)

    # patch 语料目录指向评测数据（只读），生成目录 dirty_equipment.xlsx 如缺失则跳过
    static_docs = (EVALS_DIR / "fixtures" / "docs").resolve()
    gen_docs = (EVALS_DIR / "fixtures" / "generated" / "docs").resolve()
    bs_docs = (PROJECT_DIR / BS_DOCS).resolve()
    docs_list = [d for d in (static_docs, gen_docs, bs_docs) if d.exists()]

    try:
        saved_constants = {
            "DOCS_DIRS": chroma_kb.DOCS_DIRS,
            "UPLOAD_DIR": chroma_kb.UPLOAD_DIR,
            "TABULAR_ENABLED": chroma_kb.TABULAR_ENABLED,
            "INDEX_TABLE_SCHEMA_TO_KB": chroma_kb.INDEX_TABLE_SCHEMA_TO_KB,
            "CHUNK_PROFILE": chroma_kb.CHUNK_PROFILE,
        }
        chroma_kb.DOCS_DIRS = docs_list
        chroma_kb.UPLOAD_DIR = out_dir / f"uploads_{name}"
        chroma_kb.TABULAR_ENABLED = False   # 关闭本地 DuckDB 表格引擎，专注文档切块对比
        chroma_kb.INDEX_TABLE_SCHEMA_TO_KB = False
        chroma_kb.CHUNK_PROFILE = f"bench:{name}"

        t0 = time.perf_counter()
        stats = store.sync()
        sync_sec = time.perf_counter() - t0
        if stats.get("failed_files", 0) > 0:
            raise RuntimeError(f"sync 存在失败文件: failed_files={stats.get('failed_files')}")
        col = store._get_collection()
        raw = col.get(include=["metadatas", "documents"])
        metas = raw["metadatas"] or []
        docs_all = raw["documents"] or []
    finally:
        # 还原生产常量与函数
        chroma_kb._slide_split = original_slide
        for k, v in saved_constants.items():
            setattr(chroma_kb, k, v)

    details = []
    hit1 = hit4 = 0
    rr_sum = 0.0
    search_ms = []
    for query, expected_doc, keyword_groups in QUERIES:
        t1 = time.perf_counter()
        hits = store.search(query, top_k=4)
        search_ms.append((time.perf_counter() - t1) * 1000)

        # 命中判定：Top-4 中所有「来源匹配」块的合并内容覆盖全部关键词组
        match_blocks = [(i, h) for i, h in enumerate(hits) if expected_doc in (h.get("source") or "")]
        merged = " ".join((h.get("content") or "") for _, h in match_blocks)
        covered = all(any(kw in merged for kw in group) for group in keyword_groups)
        rank = match_blocks[0][0] + 1 if (match_blocks and covered) else None
        if rank is not None:
            hit4 += 1
            rr_sum += 1.0 / rank
            if rank == 1:
                hit1 += 1
        details.append({
            "query": query,
            "expected": expected_doc,
            "hit": rank is not None,
            "rank": rank,
            "top_sources": [h.get("source", "") for h in hits],
        })

    # 结构指标（用 sync 后的真实块）
    text_bodies = [d for m, d in zip(metas, docs_all) if isinstance(m, dict) and not (m.get("source") or "").startswith("table://")]
    n_total = len(docs_all)
    result = {
        "config": name,
        "chunk_size": size,
        "chunk_overlap": overlap,
        "total_chunks": n_total,
        "avg_chunk_chars": round(statistics.mean(len(d) for d in text_bodies), 1) if text_bodies else 0.0,
        "over_480_ratio": round(sum(1 for d in text_bodies if len(d) > LOCAL_MODEL_SAFE_CHUNK_CHARS) / len(text_bodies), 4) if text_bodies else 0.0,
        "hard_truncation_ratio": round(sum(1 for d in text_bodies if _is_hard_truncated(d)) / len(text_bodies), 4) if text_bodies else 0.0,
        "sync_seconds": round(sync_sec, 2),
        "mean_search_ms": round(statistics.mean(search_ms), 1) if search_ms else 0.0,
        "hit_at_1": round(hit1 / len(QUERIES), 4),
        "hit_at_4": round(hit4 / len(QUERIES), 4),
        "mrr": round(rr_sum / len(QUERIES), 4),
        "n_queries": len(QUERIES),
        "sync_stats": {k: stats.get(k) for k in ("updated_files", "skipped_files", "failed_files", "total_chunks")},
        "details": details,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="切块策略真实混合检索对比基准")
    parser.add_argument("--env-file", default="", help="指定 .env（读取 EMBED/RERANK API 配置，密钥只读不落盘）")
    parser.add_argument("--out", default="", help="结果 JSON 输出路径")
    args = parser.parse_args()

    if args.env_file:
        os.environ["ENV_FILE"] = str(Path(args.env_file).expanduser().resolve())

    # 语料目录检查（全部只读）
    static_docs = EVALS_DIR / "fixtures" / "docs"
    bs_docs = PROJECT_DIR / BS_DOCS
    missing = [str(d) for d in (static_docs, bs_docs) if not d.exists()]
    if missing or not list(bs_docs.glob("*.txt")):
        print(f"语料缺失：{missing} 或 docs_subset 为空；请先在 Worktree 内准备博金杯数据（只读拷贝）")
        return 1

    from config import EMBED_MODEL, RERANK_MODEL
    print(f"Embed: {EMBED_MODEL} | Rerank: {RERANK_MODEL}")
    print(f"语料:{static_docs} + {bs_docs}（只读）")
    print(f"问题集:{len(QUERIES)} 道（eval_offline 4 + BS_D1~D5 5 + 招股书补充 7）")
    print("=" * 100)
    print(f"{'配置':<22}{'块数':>6}{'Hit@1':>7}{'Hit@4':>7}{'MRR':>7}{'硬截断率':>9}{'>480占比':>9}{'均长':>7}{'同步s':>7}{'检索ms':>8}")

    out_path = Path(args.out) if args.out else EVALS_DIR / "results" / f"bench_chunk_size_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 断点续跑：若 --out 指向已有文件，保留已完成且无 error 的配置结果
    existing_by_cfg: dict[str, dict] = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for item in prev.get("results", []):
                if isinstance(item, dict) and item.get("config") and "error" not in item:
                    existing_by_cfg[item["config"]] = item
        except Exception:
            pass

    results = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        out_dir = Path(tmp)
        for name, size, overlap, mode in CONFIGS:
            if name in existing_by_cfg:
                r = existing_by_cfg[name]
                results.append(r)
                print(
                    f"{r['config']:<22}{r['total_chunks']:>6}{r['hit_at_1']:>7.2%}{r['hit_at_4']:>7.2%}"
                    f"{r['mrr']:>7.2f}{r['hard_truncation_ratio']:>9.2%}{r['over_480_ratio']:>9.2%}"
                    f"{r['avg_chunk_chars']:>7.0f}{r['sync_seconds']:>7.1f}{r['mean_search_ms']:>8.0f}  [断点复用]"
                )
                continue
            try:
                r = run_config(name, size, overlap, mode, out_dir)
            except Exception as exc:
                r = {"config": name, "error": f"{type(exc).__name__}: {exc}"}
            results.append(r)
            # 单组跑完即落盘
            payload = {
                "seed": SEED,
                "n_queries": len(QUERIES),
                "queries": [{"query": q, "expected": d, "keywords": kw} for q, d, kw in QUERIES],
                "results": results,
            }
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            if "error" in r:
                print(f"{name:<22}  执行失败:{r['error']}")
                continue
            print(
                f"{r['config']:<22}{r['total_chunks']:>6}{r['hit_at_1']:>7.2%}{r['hit_at_4']:>7.2%}"
                f"{r['mrr']:>7.2f}{r['hard_truncation_ratio']:>9.2%}{r['over_480_ratio']:>9.2%}"
                f"{r['avg_chunk_chars']:>7.0f}{r['sync_seconds']:>7.1f}{r['mean_search_ms']:>8.0f}"
            )
    print("=" * 100)
    print(f"结果已保存至:{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
