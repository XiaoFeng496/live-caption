"""横向对比：Hy-MT2-1.8B / Hy-MT3-1.8B / Index-Translate-2B。

统一口径：贪心 temperature 0、max_tokens 160、不开上下文。
  - Hy-MT2 / Hy-MT3 走实机 style=v3（日英分流）
  - Index-2B 走官方 prompt（单条 user、无 system、thinking off）

语料同 bench_index.py：英语 34 / 日语 15 / 用户素材 20。
重点产出：三者汇总 + MT2 vs MT3 逐句改善/退步清单。

用法: python bench_three.py
"""
import importlib.util, os, sys, json, time, subprocess, urllib.request as ur, statistics

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(HERE, "_tmp")
os.makedirs(TMP, exist_ok=True)

_s = importlib.util.spec_from_file_location("bi", os.path.join(HERE, "test", "bench_index.py"))
bi = importlib.util.module_from_spec(_s)
_s.loader.exec_module(bi)
lc, EN, JA, USER20, judge = bi.lc, bi.EN, bi.JA, bi.USER20, bi.judge

# bench_index.py 默认找仓库内 llama/，实际运行时在 E:\llama
SRV = r"E:\llama\llama-server.exe"
if not os.path.exists(SRV):
    SRV = bi.SRV
bi.SRV = SRV  # 让 bi.start() 用同一个二进制
MODELS_DIR = os.path.join(HERE, "models")
HY2 = os.path.join(MODELS_DIR, "Hy-MT2-1.8B-Q4_K_M.gguf")
HY3 = os.path.join(MODELS_DIR, "Hy-MT3-1.8B-Q4_K_M.gguf")
IDX = os.path.join(MODELS_DIR, "Index-Translate-2B-Q4_K_M.gguf")

USER_CASES = [(c[1], c[0], "", "") for c in USER20]


def run_idx():
    """Index-2B：官方 prompt，复用 bench_index 的 post/start/stop。"""
    p = bi.start(IDX)
    if not p:
        raise RuntimeError("Index 启动失败")
    out = {}
    try:
        bi.post([{"role": "user", "content": bi.IDX_P.format("hello")}], 64)  # 预热
        for grp, cases in (("英语", EN), ("日语", JA)):
            out[grp] = bi.run(cases, lambda s: bi.post([{"role": "user", "content": bi.IDX_P.format(s)}]))
        out["用户"] = bi.run(USER_CASES, lambda s: bi.post([{"role": "user", "content": bi.IDX_P.format(s)}]))
    finally:
        bi.stop(p)
    return out


def run_hy(path, port):
    tr = lc.Translator(SRV, path, port=port, ctx=8192, use_context=False,
                       timeout=180.0, max_tokens=160, style="v3")
    tr.warmup()
    out = {}
    try:
        for grp, cases in (("英语", EN), ("日语", JA), ("用户", USER_CASES)):
            st = {"ok": 0, "miss": 0, "bad": 0, "n": 0}
            rows, lat = [], []
            for src, tag, want, forbid in cases:
                t = time.time()
                zh = tr.translate(src)
                ms = (time.time() - t) * 1000
                lat.append(ms)
                j = judge(zh, want, forbid)
                if want:
                    st["n"] += 1
                    st[{"OK": "ok", "MISS": "miss", "BAD": "bad"}[j]] += 1
                rows.append({"src": src, "tag": tag, "zh": zh, "j": j, "ms": round(ms)})
            st["rows"] = rows
            st["lat"] = round(statistics.median(lat))
            out[grp] = st
    finally:
        tr.close()
    return out


def score(rec, grp):
    v = rec[grp]
    return v["ok"], v["n"], v.get("bad", 0), v.get("miss", 0)


def diff_block(a, b):
    """a=MT2, b=MT3。返回改善/退步/持平统计与明细。"""
    stats = {"改善": [], "退步": [], "都错": []}
    for grp in ("英语", "日语"):
        for ra, rb in zip(a[grp]["rows"], b[grp]["rows"]):
            ja, jb = ra["j"], rb["j"]
            item = (grp, ra["tag"], ra["src"], ra["zh"], rb["zh"], ja, jb)
            if ja != "OK" and jb == "OK":
                stats["改善"].append(item)
            elif ja == "OK" and jb != "OK":
                stats["退步"].append(item)
            elif ja != "OK" and jb != "OK":
                stats["都错"].append(item)
    return stats


def main():
    for f in (HY2, HY3, IDX):
        if not os.path.exists(f):
            print("缺模型:", f)
            return
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
    time.sleep(1.5)

    res = {}
    for name, fn in (("Index-Translate-2B", run_idx),
                     ("Hy-MT2-1.8B", lambda: run_hy(HY2, 8815)),
                     ("Hy-MT3-1.8B", lambda: run_hy(HY3, 8831))):
        print("=" * 92)
        print(f"### {name}")
        print("=" * 92, flush=True)
        t0 = time.time()
        res[name] = fn()
        for grp in ("英语", "日语"):
            ok, n, bad, miss = score(res[name], grp)
            print(f"  {grp}: {ok}/{n}  错译 {bad}  漏译 {miss}  中位 {res[name][grp]['lat']}ms")
        print(f"  用时 {time.time() - t0:.0f}s", flush=True)
        time.sleep(1)

    json.dump(res, open(os.path.join(TMP, "_bench_three.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n" + "#" * 92)
    print("# 汇总（贪心 / max_tokens 160 / 无上下文）")
    print("#" * 92)
    print(f"{'模型':22s} {'英语':>10s} {'日语':>10s} {'错译':>6s} {'漏译':>6s} {'中位延迟':>10s}")
    for name, rec in res.items():
        e_ok, e_n, e_bad, e_miss = score(rec, "英语")
        j_ok, j_n, j_bad, j_miss = score(rec, "日语")
        lat = round((rec["英语"]["lat"] + rec["日语"]["lat"]) / 2)
        print(f"{name:22s} {e_ok:2d}/{e_n:<2d} ({e_ok/e_n*100:3.0f}%) {j_ok:2d}/{j_n:<2d} "
              f"({j_ok/j_n*100:3.0f}%) {e_bad+j_bad:6d} {e_miss+j_miss:6d} {lat:8d}ms")

    print("\n" + "#" * 92)
    print("# MT3 相比 MT2：逐句判定")
    print("#" * 92)
    s = diff_block(res["Hy-MT2-1.8B"], res["Hy-MT3-1.8B"])
    tot = sum(len(v) for v in s.values())
    print(f"  自动判定可比的 {tot} 句：改善 {len(s['改善'])}、退步 {len(s['退步'])}、都未命中 {len(s['都错'])}")
    for key in ("改善", "退步"):
        if not s[key]:
            continue
        print(f"\n  --- {key} ---")
        for grp, tag, src, za, zb, ja, jb in s[key]:
            print(f"  [{grp}/{tag}] {src[:60]}")
            print(f"      MT2({ja}) {za}")
            print(f"      MT3({jb}) {zb}")
    if s["都错"]:
        print("\n  --- 都未命中（供人工看译文变化）---")
        for grp, tag, src, za, zb, ja, jb in s["都错"]:
            print(f"  [{grp}/{tag}] {src[:60]}")
            print(f"      MT2({ja}) {za}")
            print(f"      MT3({jb}) {zb}")

    print("\n" + "#" * 92)
    print("# 用户素材 20：MT2 vs MT3 逐句")
    print("#" * 92)
    for ra, rb in zip(res["Hy-MT2-1.8B"]["用户"]["rows"], res["Hy-MT3-1.8B"]["用户"]["rows"]):
        same = "  " if ra["zh"] == rb["zh"] else "≠ "
        print(f"{same}[{ra['tag']:4s}] {ra['src'][:52]}")
        print(f"     MT2 {ra['zh']}")
        print(f"     MT3 {rb['zh']}")
    print(f"\n结果已写入 {os.path.join(TMP, '_bench_three.json')}")


if __name__ == "__main__":
    main()
