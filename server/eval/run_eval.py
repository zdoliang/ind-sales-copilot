#!/usr/bin/env python3
"""
检索质量评测：量化 BM25短路修复 + Rerank + 查询改写 的效果
=========================================================

评测口径
  - hit@1 / hit@3 / MRR : 检索 Top-N 命中 gold 问题（任一 gold 命中即算对）
  - direct_acc          : 系统"直接返回KB答案"的决策正确率（返回的答案确实属于gold）
  - false_direct        : 负例（KB本不该答，如图片/天气/新闻类消息）被直接KB回答的数量
  - 分类别统计 + 逐条明细

三种模式
  old  : 复刻改动前的 KnowledgeBase.search（本地BM25短路 → ES），查询=原消息   —— 基线
  new  : 当前 server.py 的 retrieve（向量+BM25并行召回 → RRF/精排 → 阈值），
         多轮用例先经查询改写                                                —— 修复后
  abl  : 消融：new 但关掉 rerank（--no-rerank）/ 关掉改写（--no-rewrite）

依赖：联网调用 Jina embeddings（+可选 rerank / router LLM）。不需要 ES——
37 条规模下内存余弦与 ES cosine dense_vector 完全同口径。

用法（在 server/ 目录下）
  ./venv/bin/python eval/run_eval.py            # old vs new 对比
  ./venv/bin/python eval/run_eval.py --modes new --no-rerank
  ./venv/bin/python eval/run_eval.py --limit 10 # 冒烟测试前10条
"""
import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent   # server/
sys.path.insert(0, str(BASE))

import server  # noqa: E402  复用 JinaEmbedder/BM25/配置，不会启动服务


# ============================================================
# 旧逻辑复刻（改动前 server.py 的 KnowledgeBase.search 行为）
#   1. 本地 BM25 有任何 score>0 即短路返回（不再走向量）
#   2. BM25 无命中 → ES 混合搜索（评测环境无 ES，则返回空）
#   并复刻旧的"直接返回KB"判定：路由关键词命中BM25类 或 问候语 且有结果
# ============================================================
class LegacyKB:
    def __init__(self, entries, embedder):
        self.entries = entries
        self.bm25 = server.BM25(k1=server.BM25_K1, b=server.BM25_B)
        self.bm25.fit([e["question"] for e in entries])
        self.embedder = embedder

    async def search(self, query: str):
        q = query.strip()
        if not q:
            return []
        hits = self.bm25.search(q, server.BM25_FALLBACK_TOP_K)
        if hits:
            return [{"question": self.entries[i]["question"],
                     "answer": self.entries[i]["answer"],
                     "score": s, "score_kind": "bm25_local"} for i, s in hits]
        # 旧逻辑此时才会尝试 ES；评测环境无 ES → 空
        return []


LEGACY_BM25_KEYWORDS = server.ReplyEngine.BM25_KEYWORDS


def legacy_would_direct(message: str) -> bool:
    """旧主流程：问候语 或 路由含BM25关键词 且检索有结果 → 原样吐KB答案"""
    m = message.strip().lower()
    if m in server.ReplyEngine.GREETING_WORDS:
        return True
    return any(kw.lower() in m for kw in LEGACY_BM25_KEYWORDS)


# ============================================================
# 指标
# ============================================================
def case_metrics(ranked_questions: list[str], gold: list[str]) -> dict:
    top1 = ranked_questions[0] if ranked_questions else None
    top3 = ranked_questions[:3]
    hit1 = top1 in gold if gold else None
    hit3 = any(q in gold for q in top3) if gold else None
    rr = 0.0
    if gold:
        for rank, q in enumerate(ranked_questions, 1):
            if q in gold:
                rr = 1.0 / rank
                break
    return {"hit1": hit1, "hit3": hit3, "rr": rr}


def summarize(rows: list[dict]) -> dict:
    matched = [r for r in rows if r["gold"]]          # 正例
    out = {"cases": len(rows), "positive": len(matched)}
    if matched:
        out["hit@1"] = round(statistics.mean(1.0 if r["hit1"] else 0.0 for r in matched), 3)
        out["hit@3"] = round(statistics.mean(1.0 if r["hit3"] else 0.0 for r in matched), 3)
        out["MRR"] = round(statistics.mean(r["rr"] for r in matched), 3)
    # 直答决策正确性：系统直接返回KB答案时，答案是否属于 gold
    directs = [r for r in rows if r["direct"]]
    if directs:
        out["direct_n"] = len(directs)
        out["direct_acc"] = round(
            statistics.mean(1.0 if (r["gold"] and r["top1"] in r["gold"]) else 0.0
                            for r in directs), 3)
    negatives = [r for r in rows if not r["gold"]]
    out["negative_n"] = len(negatives)
    out["false_direct"] = sum(1 for r in negatives if r["direct"])
    return out


def print_table(title: str, agg: dict[str, dict]):
    cols = ["hit@1", "hit@3", "MRR", "direct_acc", "direct_n", "false_direct"]
    w = 12
    print(f"\n{title}")
    print("mode".ljust(12) + "".join(c.ljust(w) for c in cols))
    print("-" * (12 + w * len(cols)))
    for mode, s in agg.items():
        print(mode.ljust(12) + "".join(
            (str(s.get(c, "-")) if s.get(c) is not None else "-").ljust(w) for c in cols))


# ============================================================
# 主流程
# ============================================================
async def run_case_new(kb: server.KnowledgeBase, case: dict, use_rerank: bool,
                       use_rewrite: bool) -> tuple[list[str], bool]:
    query = case["query"]
    if use_rewrite and case.get("history"):
        uid = f"eval_{case['id']}"
        for role, text in case["history"]:
            server.conversation_store.add(uid, role, text)
        query = await server.reply_engine._rewrite_query(case["query"], uid) or case["query"]

    old_rr = kb.reranker
    if not use_rerank:
        kb.reranker = None
    try:
        results = await kb.retrieve(query)
    finally:
        kb.reranker = old_rr

    ranked = [r["question"] for r in results]
    direct = bool(ranked) and kb.can_direct_answer(results[0])
    return ranked, direct


async def run_case_old(kb: LegacyKB, case: dict) -> tuple[list[str], bool]:
    results = await kb.search(case["query"])
    ranked = [r["question"] for r in results]
    direct = bool(ranked) and legacy_would_direct(case["query"])
    return ranked, direct


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="old,new", help="逗号分隔: old,new")
    ap.add_argument("--no-rerank", action="store_true", help="新模式关闭精排（消融）")
    ap.add_argument("--no-rewrite", action="store_true", help="新模式关闭查询改写（消融）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).parent / "results.json"))
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",")]

    dataset = json.loads((Path(__file__).parent / "dataset.json").read_text(encoding="utf-8"))
    cases = dataset["cases"]
    if args.limit:
        cases = cases[: args.limit]

    entries = server.knowledge_base.entries
    print(f"[评测] 知识库 {len(entries)} 条 | 用例 {len(cases)} 条 | 模式 {modes}")
    print(f"[评测] rerank={'关' if args.no_rerank else '开'} | "
          f"rewrite={'关' if args.no_rewrite else '开'}")

    # 预热向量缓存（一次批量编码全部问题）
    t0 = time.time()
    ok = await server.knowledge_base.ensure_vectors()
    print(f"[评测] 向量就绪: {ok} ({time.time()-t0:.1f}s)")

    legacy = LegacyKB(entries, server.jina_embedder)

    all_rows: dict[str, list[dict]] = {m: [] for m in modes}
    for idx, case in enumerate(cases, 1):
        gold = case.get("gold", [])
        for mode in modes:
            if mode == "old":
                ranked, direct = await run_case_old(legacy, case)
            else:
                ranked, direct = await run_case_new(
                    server.knowledge_base, case,
                    use_rerank=not args.no_rerank,
                    use_rewrite=not args.no_rewrite)
            m = case_metrics(ranked, gold)
            all_rows[mode].append({
                "id": case["id"], "category": case["category"],
                "query": case["query"],
                "gold": gold, "top1": ranked[0] if ranked else None,
                "top3": ranked[:3], "direct": direct, **m,
            })
        r0 = all_rows[modes[-1]][-1]
        print(f"  [{idx:02d}/{len(cases)}] {case['id']} '{case['query'][:16]}' "
              f"→ top1: {r0['top1'] or '∅'} | 直答: {'Y' if r0['direct'] else 'N'} "
              f"| {'✅' if (not gold and not r0['direct']) or (gold and r0['top1'] in gold) else '❌'}")

    agg = {m: summarize(rows) for m, rows in all_rows.items()}

    # 按类别
    cats = sorted({c["category"] for c in cases})
    cat_rows = []
    print("\n分类别 hit@1 / hit@3 / false_direct")
    header = "category".ljust(12) + "".join(f"{m}(1/3/误)".ljust(14) for m in modes)
    print(header)
    for cat in cats:
        line = cat.ljust(12)
        per = {}
        for m in modes:
            rows = [r for r in all_rows[m] if r["category"] == cat and r["gold"]]
            negs = [r for r in all_rows[m] if r["category"] == cat and not r["gold"]]
            h1 = statistics.mean(1.0 if r["hit1"] else 0 for r in rows) if rows else None
            h3 = statistics.mean(1.0 if r["hit3"] else 0 for r in rows) if rows else None
            fd = sum(1 for r in negs if r["direct"])
            per[m] = (h1, h3, fd)
            line += (f"{h1:.2f}/{h3:.2f}/{fd}" if rows else f"-/-/{fd}").ljust(14)
        print(line)
        cat_rows.append({"category": cat, **{m: per[m] for m in modes}})

    print_table("总体指标", agg)

    out = {"meta": {"kb_size": len(entries), "modes": modes,
                    "rerank": not args.no_rerank, "rewrite": not args.no_rewrite,
                    "timestamp": time.strftime("%F %T")},
           "aggregate": agg, "by_category": cat_rows,
           "details": all_rows}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[评测] 明细已存: {args.out}")

    # 提升摘要
    if len(modes) == 2 and all(m in agg for m in ("old", "new")):
        o, n = agg["old"], agg["new"]
        for k in ("hit@1", "hit@3", "MRR", "direct_acc"):
            if o.get(k) is not None and n.get(k) is not None:
                print(f"  Δ{k}: {o[k]:+.3f} → {n[k]:+.3f}  ({n[k]-o[k]:+.3f})")
        print(f"  Δfalse_direct: {o['false_direct']} → {n['false_direct']} (越少越好)")


if __name__ == "__main__":
    asyncio.run(main())
