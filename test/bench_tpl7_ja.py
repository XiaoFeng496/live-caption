# -*- coding: utf-8 -*-
"""补充测试：日语也带背景（现状刻意不让日语进 hist）。

现状 rationale：system 里挂译文，日语 15/15 → 12/15 → 9/15（带 1/2 句）。
这里验证：把背景放在 user 的【背景信息】而不是 system 尾巴，日语还会不会退化。

三组：
  base     日语，无背景
  ctxsys   日语，system 尾巴挂 1/2 句译文（复现现状的退化）
  tpl7ja   日语，user 【背景信息】挂 1/2 句（原文+译文）
用法: .venv/Scripts/python.exe test/bench_tpl7_ja.py
"""
import importlib.util, os, sys, json, time, subprocess, statistics

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(HERE, "_tmp")

_s = importlib.util.spec_from_file_location("bp", os.path.join(HERE, "test", "bench_prompt_struct.py"))
bp = importlib.util.module_from_spec(_s)
_s.loader.exec_module(bp)
lc, JA, judge = bp.lc, bp.JA, bp.judge


def run(variant, keep):
    """keep=N：hist 保留 N 句（0=不带背景）。日语一律进 hist。"""
    hist, rows, lat = [], [], []
    for src, tag, want, forbid in JA:
        cur = hist[-keep:] if keep else []
        msgs = bp.build("tpl7" if variant == "tpl7ja" else variant, src, cur)
        raw, ms, ct = bp.post(msgs)
        zh = lc._clean_tr(raw)
        if lc._untranslated(zh, src):
            zh = ""
        lat.append(ms)
        rows.append({"tag": tag, "src": src, "zh": zh, "j": judge(zh, want, forbid)})
        if zh and keep:
            hist.append((src, zh))
    ok = sum(1 for r in rows if r["j"] == "OK")
    n = sum(1 for r in rows if r["j"] != "?")
    bad = [r for r in rows if r["j"] == "BAD"]
    miss = [r for r in rows if r["j"] == "MISS"]
    return {"ok": ok, "n": n, "bad": bad, "miss": miss, "rows": rows,
            "lat": round(statistics.median(lat))}


def main():
    proc = subprocess.Popen(
        [bp.SRV, "-m", bp.MODEL, "-ngl", "99", "--port", str(bp.PORT), "-c", "8192",
         "--no-webui", "--log-disable", "-np", "1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        if not bp.wait():
            print("server 没起来")
            return
        bp.post([{"role": "user", "content": "你好"}], 16)
        res = {}
        plan = [("base_0", "base", 0), ("ctx_1", "ctxsys", 1), ("ctx_2", "ctxsys", 2),
                ("tpl7_1", "tpl7ja", 1), ("tpl7_2", "tpl7ja", 2)]
        for label, variant, keep in plan:
            res[label] = run(variant, keep)
            r = res[label]
            print(f"{label:8s} {r['ok']:2d}/{r['n']}  BAD {len(r['bad'])}  MISS {len(r['miss'])}  "
                  f"中位 {r['lat']}ms", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

    json.dump(res, open(os.path.join(TMP, "_bench_tpl7_ja.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n" + "#" * 88)
    print("# 日语 15 句：带 1 句 / 2 句背景，两种摆法对比")
    print("#" * 88)
    print(f"{'方案':16s} {'命中':>8s} {'BAD':>5s} {'MISS':>5s}")
    for label, r in res.items():
        print(f"{label:16s} {r['ok']:2d}/{r['n']:<2d} {len(r['bad']):5d} {len(r['miss']):5d}")

    print("\n--- 与 base 相比判定变差的句子 ---")
    # 注意：必须按索引配对，不能按 tag——「再来週」「先月末」共用 tag「泛化-时间」，
    # 用 tag 当字典键会把两条互相覆盖，打印出别的句子的译文。
    base_rows = res["base_0"]["rows"]
    for label, r in res.items():
        if label == "base_0":
            continue
        worse = [(b, x) for b, x in zip(base_rows, r["rows"])
                 if b["j"] == "OK" and x["j"] != "OK"]
        if worse:
            print(f"\n  {label}:")
            for b, x in worse:
                print(f"    [{x['tag']}] {x['src'][:44]}")
                print(f"       base  {b['zh']}")
                print(f"       {label:6s} {x['zh']}")
    print("\n结果已写入", os.path.join(TMP, "_bench_tpl7_ja.json"))


if __name__ == "__main__":
    main()
