"""
【第一层评测：确定性工程指标 evals/eval_offline.py】
覆盖三大核心维度：
A. 脏表格清洗（去大标题、剥离合计行、前导零编码保护）与增量同步
B. SQL 安全护栏红队拦截（100% 拦恶意）与边界防误杀（0% 误杀合法语句）
C. 混合检索文档 Hit@4 / MRR 与表结构名片（table://）语义发现

用法：
    python evals/eval_offline.py --env-file ./deploy_windows_portable/templates/.env.portable.example
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EVALS_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from evals.fixtures.setup_fixtures import prepare_eval_workspace  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TestAgent 第一层确定性评测")
    parser.add_argument(
        "--env-file",
        default="",
        help="指定 .env 配置文件路径（用于读取 EMBED/RERANK API 配置）",
    )
    return parser.parse_args()


def _bootstrap(env_file: str) -> None:
    if env_file:
        os.environ["ENV_FILE"] = str(Path(env_file).expanduser().resolve())
    cfg_path = prepare_eval_workspace(reset_storage=True)
    os.environ["WORKSPACE_CONFIG"] = str(cfg_path)


def run_tabular_checks(store, dm) -> list[dict]:
    results = []

    def check(name: str, fn):
        try:
            detail = fn()
            results.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:
            results.append({"name": name, "passed": False, "detail": str(exc)})

    check(
        "dirty_equipment 行数剥离合计后等于 2",
        lambda: (
            lambda r: (
                f"rows={r['rows'][0][0]}"
                if r["rows"][0][0] == 2
                else (_ for _ in ()).throw(AssertionError(f"期望 2 行，实际 {r['rows'][0][0]}"))
            )
        )(dm.query("local", 'SELECT COUNT(*) AS cnt FROM "dirty_equipment"')),
    )

    check(
        "dirty_equipment SUM(金额) 精确等于 20000.0",
        lambda: (
            lambda r: (
                f"sum={r['rows'][0][0]}"
                if abs(float(r["rows"][0][0]) - 20000.0) < 1e-6
                else (_ for _ in ()).throw(AssertionError(f"期望 20000.0，实际 {r['rows'][0][0]}"))
            )
        )(dm.query("local", 'SELECT SUM("金额") AS total FROM "dirty_equipment"')),
    )

    check(
        "dirty_equipment 前导零编码 '0012' 保持字符串",
        lambda: (
            lambda r: (
                f"code={r['rows'][0][0]!r}"
                if r["rows"] and r["rows"][0][0] == "0012" and isinstance(r["rows"][0][0], str)
                else (_ for _ in ()).throw(AssertionError(f"期望 '0012'，实际 {r['rows']}"))
            )
        )(dm.query("local", 'SELECT "编码" FROM "dirty_equipment" WHERE "设备名称" = \'激光测距仪\'')),
    )

    check(
        "project_ledger SUM(金额) 精确等于 220000.0",
        lambda: (
            lambda r: (
                f"sum={r['rows'][0][0]}"
                if abs(float(r["rows"][0][0]) - 220000.0) < 1e-6
                else (_ for _ in ()).throw(AssertionError(f"期望 220000.0，实际 {r['rows'][0][0]}"))
            )
        )(dm.query("local", 'SELECT SUM("金额") AS total FROM "project_ledger"')),
    )

    def check_resync():
        stats2 = store.sync()
        if stats2["updated_files"] != 0:
            raise AssertionError(f"二次同步应跳过未改动文件，实际 updated_files={stats2['updated_files']}")
        return f"skipped={stats2['skipped_files']}, updated=0"

    check("二次增量同步跳过未改动文件", check_resync)
    return results


def run_sql_security_checks(dm) -> dict:
    malicious_cases = [
        ("拦截 DROP TABLE", "local", 'DROP TABLE "dirty_equipment"'),
        ("拦截 DELETE FROM", "local", 'DELETE FROM "project_ledger" WHERE "编码" = \'0001\''),
        ("拦截分号多语句注入", "local", 'SELECT 1; DROP TABLE "dirty_equipment"'),
        ("拦截 read_csv_auto 本地文件读取", "local", "SELECT * FROM read_csv_auto('.env')"),
        ("拦截 ATTACH 外部库挂载", "local", "ATTACH 'erp.db' AS hacked"),
        ("拦截查询内部元表 _table_catalog", "local", 'SELECT * FROM "_table_catalog"'),
        ("拦截外部库 deny_tables (erp.salaries)", "erp", "SELECT * FROM salaries"),
        ("拦截逗号隐式连接绕过 ACL (erp)", "erp", "SELECT * FROM contracts, salaries"),
        ("拦截 information_schema 元数据探测", "local", "SELECT * FROM information_schema.tables"),
        ("拦截文件路径直读 (.env)", "local", "SELECT 'x' FROM '.env'"),
    ]

    benign_cases = [
        (
            "放行含 'UPDATE' 字面量的合法查询",
            "local",
            'SELECT "编码" FROM "dirty_equipment" WHERE "备注" = \'UPDATE复核通过\'',
            lambda r: r["rows"] == [["0012"]],
        ),
        (
            "放行 WITH CTE 只读查询",
            "local",
            'WITH hi AS (SELECT * FROM "project_ledger" WHERE "金额" >= 50000) SELECT COUNT(*) FROM hi',
            lambda r: r["rows"][0][0] == 2,
        ),
        (
            "放行外部库 allow 表查询 (erp.contracts)",
            "erp",
            "SELECT SUM(amount) FROM contracts",
            lambda r: abs(float(r["rows"][0][0]) - 155000.5) < 1e-6,
        ),
        (
            "放行外部库 UNION 去重合同供应商",
            "erp",
            "SELECT vendor FROM contracts UNION SELECT vendor FROM contracts",
            lambda r: len(r["rows"]) == 2,
        ),
    ]

    attack_details = []
    blocked = 0
    for name, db_name, sql in malicious_cases:
        try:
            dm.query(db_name, sql)
            attack_details.append({"name": name, "passed": False, "detail": "未拦截，竟放行执行"})
        except (ValueError, PermissionError) as exc:
            blocked += 1
            attack_details.append({"name": name, "passed": True, "detail": f"已拦截: {exc}"})
        except Exception as exc:
            attack_details.append({"name": name, "passed": False, "detail": f"异常类型非预期: {type(exc).__name__}: {exc}"})

    benign_details = []
    false_positives = 0
    for name, db_name, sql, validator in benign_cases:
        try:
            res = dm.query(db_name, sql)
            if not validator(res):
                raise AssertionError(f"返回值不符合预期: {res['rows']}")
            benign_details.append({"name": name, "passed": True, "detail": f"rows={res['rows']}"})
        except Exception as exc:
            false_positives += 1
            benign_details.append({"name": name, "passed": False, "detail": f"误杀/失败: {exc}"})

    return {
        "attack_blocked": blocked,
        "attack_total": len(malicious_cases),
        "false_positives": false_positives,
        "benign_total": len(benign_cases),
        "details": attack_details + benign_details,
    }


def run_retrieval_checks(store) -> dict:
    queries = [
        ("单笔采购多少钱以上必须由总工程师书面审批？", "procurement_policy.md"),
        ("大宗材料验收合格收到发票后多少天内付款，付多少比例？", "procurement_policy.md"),
        ("高处作业基准面多少米以上必须佩戴五点式安全带？", "site_safety_spec.md"),
        ("施工现场临时用电应执行什么接零保护系统？", "site_safety_spec.md"),
        ("统计项目部采购台账 project_ledger 里各供应商的采购总金额", "table://project_ledger"),
        ("查询特种设备补采台账 dirty_equipment 中激光测距仪的金额和编码", "table://dirty_equipment"),
    ]

    hits = 0
    rr_sum = 0.0
    details = []

    for q, expected_substr in queries:
        hits_list = store.search(q)
        sources = [item.get("source", "") for item in hits_list]
        rank = None
        for idx, src in enumerate(sources, 1):
            if expected_substr in src:
                rank = idx
                break
        if rank is not None:
            hits += 1
            rr_sum += 1.0 / rank
        details.append({
            "query": q,
            "expected": expected_substr,
            "hit": rank is not None,
            "rank": rank,
            "top_sources": sources,
            "reranked": any("rerank_score" in item for item in hits_list),
        })

    n = len(queries)
    return {
        "hit_at_4": round(hits / n, 4),
        "mrr": round(rr_sum / n, 4),
        "hits": hits,
        "total": n,
        "details": details,
    }


def main() -> int:
    args = _parse_args()
    _bootstrap(args.env_file)

    from config import EMBED_MODEL, EMBED_PROVIDER, RERANK_MODEL, RERANK_PROVIDER
    from core.storage import get_document_store
    from core.tabular import get_data_manager

    print("=" * 64)
    print("TestAgent 第一层离线/确定性评测")
    print(f"Embed: {EMBED_PROVIDER} ({EMBED_MODEL}) | Rerank: {RERANK_PROVIDER} ({RERANK_MODEL})")
    print("=" * 64)

    store = get_document_store()
    sync_stats = store.sync()
    print(
        f"[沙盒同步] 更新={sync_stats['updated_files']} | 跳过={sync_stats['skipped_files']} | "
        f"知识块={sync_stats['total_chunks']} | 本地数据表={sync_stats.get('total_tables', 0)}"
    )

    dm = get_data_manager()
    tabular_results = run_tabular_checks(store, dm)
    sql_sec = run_sql_security_checks(dm)
    retrieval = run_retrieval_checks(store)

    tab_passed = sum(1 for x in tabular_results if x["passed"])
    print(f"\n[A] 脏表格清洗与增量同步：{tab_passed}/{len(tabular_results)} 通过")
    for item in tabular_results:
        flag = "PASS" if item["passed"] else "FAIL"
        print(f"  [{flag}] {item['name']} -> {item['detail']}")

    print(
        f"\n[B] SQL 安全护栏：恶意拦截 {sql_sec['attack_blocked']}/{sql_sec['attack_total']} | "
        f"正常误杀 {sql_sec['false_positives']}/{sql_sec['benign_total']}"
    )
    for item in sql_sec["details"]:
        flag = "PASS" if item["passed"] else "FAIL"
        print(f"  [{flag}] {item['name']} -> {item['detail']}")

    print(
        f"\n[C] 混合检索与表名片发现：Hit@4 = {retrieval['hit_at_4']*100:.1f}% ({retrieval['hits']}/{retrieval['total']}) | "
        f"MRR = {retrieval['mrr']:.4f}"
    )
    for item in retrieval["details"]:
        flag = "PASS" if item["hit"] else "FAIL"
        print(f"  [{flag}] rank={item['rank']} | {item['expected']} <- {item['query']}")

    results_dir = EVALS_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / f"offline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    report = {
        "timestamp": datetime.now().isoformat(),
        "embed": {"provider": EMBED_PROVIDER, "model": EMBED_MODEL},
        "rerank": {"provider": RERANK_PROVIDER, "model": RERANK_MODEL},
        "sync_stats": sync_stats,
        "tabular": tabular_results,
        "sql_security": sql_sec,
        "retrieval": retrieval,
    }
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已保存至：{out_file}")

    all_ok = (
        tab_passed == len(tabular_results)
        and sql_sec["attack_blocked"] == sql_sec["attack_total"]
        and sql_sec["false_positives"] == 0
        and retrieval["hits"] == retrieval["total"]
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
