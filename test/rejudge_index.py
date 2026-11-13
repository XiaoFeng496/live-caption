"""用更新后的 want 表离线重判历史结果，避免判分表覆盖不足造成误伤。

判分表本次只补同义表达（不放宽语义）：
  I'm all ears  + 在听          flaky      + 稳定（覆盖「不太稳定」）
  Never mind    + 别在意        細長い箱    + 长长
  顔が広い      + 认识的人多

读取 _tmp/_bench_api3.json（API 三档）与 _tmp/_bench_index.json（本地 2B / Hy 历史），
不重跑模型，只重新判分。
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
            changed.append((row["src"][:40], row.get("j"), j))
    return ok, n, bad, changed


def show(label, ok, n, bad, changed):
    print(f"{label:24s} {ok:2d}/{n:2d} ({ok/n*100:3.0f}%)  错译 {bad}", end="")
    if changed:
        print("   [重判改动]", "; ".join(f"{s} {a}->{b}" for s, a, b in changed))
    else:
        print()


api = json.load(open(os.path.join(TMP, "_bench_api3.json"), encoding="utf-8"))
print("== API 三档（重判后）==")
for key in ("2B", "9B", "35B"):
    if key not in api:
        continue
    for name, cases in (("英语", bi.EN), ("日语", bi.JA)):
        r = api[key][name]
        ok, n, bad, ch = rejudge(r, cases)
        show(f"Index-{key} {name}", ok, n, bad, ch)
        r["ok"], r["n"], r["bad"] = ok, n, bad

old = json.load(open(os.path.join(TMP, "_bench_index.json"), encoding="utf-8"))
print("\n== 历史基线（重判后）==")
for mname, spec in (("Index-2B 本地Q4", "Index-Translate-2B"),
                    ("Hy-MT2-1.8B", "Hy-MT2-1.8B")):
    node = old[spec]
    groups = [(spec, node)] if "英语" in node else [(f"{mname} 无ctx", node["无ctx"]),
                                                    (f"{mname} 有ctx", node["有ctx"])]
    for label, blk in groups:
        for name, cases in (("英语", bi.EN), ("日语", bi.JA)):
            ok, n, bad, ch = rejudge(blk[name], cases)
            show(f"{label} {name}", ok, n, bad, ch)

json.dump(api, open(os.path.join(TMP, "_bench_api3.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n已回写 _tmp/_bench_api3.json")
