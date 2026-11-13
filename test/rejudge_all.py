"""判分表补同义词后，离线重判所有已跑过的结果（不重跑模型）。

本次补：arm and a leg +代价太高/代价高、Fair enough +说得对、
耳が痛い +难堪、それな +是啊/没错。

读取：_tmp/_bench_generic9b.json（OmniCoder / Qwen3.5-9B）
      _tmp/_bench_api3.json（在线 Index 2B/9B/35B）
      _tmp/_bench_index.json（本地 Index-2B / Hy-MT2）
用法: python rejudge_all.py
"""
import importlib.util, json, os, sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(HERE, "_tmp")

_s = importlib.util.spec_from_file_location("bi", os.path.join(HERE, "test", "bench_index.py"))
bi = importlib.util.module_from_spec(_s)
_s.loader.exec_module(bi)
judge = bi.judge


def rejudge(blk, cases):
    want_of = {src: (w, f) for src, _, w, f in cases}
    ok = n = bad = 0
    changed = []
    for row in blk["rows"]:
        w, f = want_of.get(row["src"], ("", ""))
        if not w:
            continue
        n += 1
        j = judge(row["zh"], w, f)
        if j == "OK":
            ok += 1
        elif j == "BAD":
            bad += 1
        if j != row.get("j") and row.get("j") in ("OK", "MISS", "BAD"):
            changed.append((row["src"][:34], row.get("j"), j))
        row["j"] = j
    blk["ok"], blk["n"], blk["bad"] = ok, n, bad
    return ok, n, bad, changed


def line(label, ok, n, bad, changed):
    s = f"{label:28s} {ok:2d}/{n:2d} ({ok/n*100:3.0f}%)  错译 {bad}"
    if changed:
        s += "   改动: " + "; ".join(f"{a} {b}->{c}" for a, b, c in changed)
    print(s)


gen = json.load(open(os.path.join(TMP, "_bench_generic9b.json"), encoding="utf-8"))
api = json.load(open(os.path.join(TMP, "_bench_api3.json"), encoding="utf-8"))
old = json.load(open(os.path.join(TMP, "_bench_index.json"), encoding="utf-8"))

print("== 通用 9B（本地，官方 prompt）==")
for name, rec in gen.items():
    for grp, cases in (("英语", bi.EN), ("日语", bi.JA)):
        line(f"{name[:20]} {grp}", *rejudge(rec[grp], cases))
json.dump(gen, open(os.path.join(TMP, "_bench_generic9b.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

print("\n== 在线 Index 三档 ==")
for k in ("2B", "9B", "35B"):
    for grp, cases in (("英语", bi.EN), ("日语", bi.JA)):
        line(f"Index-{k} {grp}", *rejudge(api[k][grp], cases))
json.dump(api, open(os.path.join(TMP, "_bench_api3.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

print("\n== 历史基线 ==")
for label, node in (("Index-2B 本地Q4", old["Index-Translate-2B"]),
                    ("Hy-MT2-1.8B 无ctx", old["Hy-MT2-1.8B"]["无ctx"]),
                    ("Hy-MT2-1.8B 有ctx", old["Hy-MT2-1.8B"]["有ctx"])):
    for grp, cases in (("英语", bi.EN), ("日语", bi.JA)):
        if grp in node:
            line(f"{label} {grp}", *rejudge(node[grp], cases))
print("\n已回写 _bench_generic9b.json / _bench_api3.json")
