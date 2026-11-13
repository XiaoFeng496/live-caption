"""对 bench_knowledge_ctx.py 的结果做人工判分汇总。

判分是人工逐句核对语义后写死的（不是自动匹配关键词），所以能复现、也能逐条复核。
标准：1=对，0.5=勉强/信息漏一半，0=错或改变原意。
考点分三类：元语言指代（knowledge 作为被讨论的词）、碎片句补全、语义准确。
"""
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (句号, 考点, {(后端): (无ctx, 多轮)})
# 语料单一来源：工作区 corpus/translation_corpus.py（本目录不再内嵌副本）
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from corpus_bridge import KNOWLEDGE_CASES  # noqa: E402
CASES = KNOWLEDGE_CASES



def load(backend):
    p = os.path.join(ROOT, "_tmp", f"_bench_knowledge_{backend}.json")
    return json.load(open(p, encoding="utf-8"))


def main():
    for backend in ("9B", "local9b", "local2b"):
        d = load(backend)
        print("=" * 78)
        print(f"后端 {backend}")
        for k in ("无ctx", "多轮"):
            st = {x: v for x, v in d[k].items() if x != "rows"}
            print(f"  {k}: {st}")

        # 元语言一致性
        for k in ("无ctx", "多轮"):
            rows = d[k]["rows"]
            idx = [r for r in rows if re.search(r"knowledge", r["src"], re.I)]
            zh = sum(1 for r in idx if "知识" in r["zh"])
            en = sum(1 for r in idx if re.search(r"knowledge", r["zh"], re.I))
            print(f"  {k}: 含 knowledge {len(idx)} 句 → 译作「知识」{zh}，保留英文 {en}")

        # 考点分
        tot = {"无ctx": 0, "多轮": 0}
        print(f"\n  {'句':>4} {'无ctx':>5} {'多轮':>5}  考点")
        for cid, note, m in CASES:
            a, b = m[backend]
            tot["无ctx"] += a
            tot["多轮"] += b
            print(f"  {cid:>4} {a:>5} {b:>5}  {note}")
        n = len(CASES)
        print(f"\n  合计：无ctx {tot['无ctx']}/{n} = {tot['无ctx']/n*100:.0f}%"
              f"  →  多轮 {tot['多轮']}/{n} = {tot['多轮']/n*100:.0f}%\n")


if __name__ == "__main__":
    main()