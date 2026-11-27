"""Hy-MT3-1.8B 采样参数对照：现行 MT2 参数 vs Hy-MT3 官方推荐参数。

与 bench_sampling.py 同一套语料与判分：英语 34 / 日语 15 / 用户素材 20。
prompt 走实机 style=v3（日英分流），不开上下文，唯一变量是采样参数。

A  现行 MT2 参数   temperature 0（贪心）/ max_tokens 160
B  官方全套        temperature 0.7 / top_p 0.6 / top_k 20 / repeat_penalty 1.05 / max_tokens 4096
C  官方采样 + 160  隔离 max_tokens 的影响

B 跑 3 遍看随机性；A/C 各 1 遍。
用法: python bench_hy3.py
"""
import importlib.util, os, sys, json, time, statistics

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(HERE, "_tmp")
os.makedirs(TMP, exist_ok=True)

_s = importlib.util.spec_from_file_location("bi", os.path.join(HERE, "test", "bench_index.py"))
bi = importlib.util.module_from_spec(_s)
_s.loader.exec_module(bi)
lc = bi.lc
EN, JA, USER20 = bi.EN, bi.JA, bi.USER20
judge = bi.judge

SRV = r"E:\llama\llama-server.exe"
MODEL = os.path.join(HERE, "models", "Hy-MT3-1.8B-Q4_K_M.gguf")

OFFICIAL = {"temperature": 0.7, "top_p": 0.6, "top_k": 20, "repeat_penalty": 1.05}
CONFIGS = [
    ("A 现行MT2参数", {}, 160, 1),
    ("B 官方全套", OFFICIAL, 4096, 3),
    ("C 官方采样+160", OFFICIAL, 160, 1),
]


def make(sampling, mt):
    tr = lc.Translator(SRV, MODEL, port=8831, ctx=8192, use_context=False,
                       timeout=180.0, max_tokens=mt, style="v3")
    tr.sampling = dict(sampling)
    tr.warmup()
    return tr


def run(tr):
    out = {}
    lat, long_out = [], []
    for grp, cases in (("英语", EN), ("日语", JA), ("用户", [(c[1], c[0], "", "") for c in USER20])):
        rows = []
        ok = n = bad = miss = 0
        for src, tag, want, forbid in cases:
            t = time.time()
            zh = tr.translate(src)
            ms = (time.time() - t) * 1000
            lat.append(ms)
            j = judge(zh, want, forbid)
            if want:
                n += 1
                if j == "OK":
                    ok += 1
                elif j == "BAD":
                    bad += 1
                elif j == "MISS":
                    miss += 1
            if len(zh) > 120:
                long_out.append((tag, len(zh)))
            rows.append({"src": src, "tag": tag, "zh": zh, "j": j, "ms": round(ms)})
        out[grp] = {"ok": ok, "n": n, "bad": bad, "miss": miss, "rows": rows}
    return {"groups": out, "lat": round(statistics.median(lat)), "long": long_out}


def main():
    if not os.path.exists(MODEL):
        print("模型不存在:", MODEL)
        return
    res = {}
    for label, sampling, mt, reps in CONFIGS:
        print("=" * 88)
        print(f"### {label}   sampling={sampling}  max_tokens={mt}  跑 {reps} 遍")
        print("=" * 88, flush=True)
        runs = []
        tr = make(sampling, mt)
        try:
            for r in range(reps):
                one = run(tr)
                runs.append(one)
                e, j = one["groups"]["英语"], one["groups"]["日语"]
                print(f"  第{r+1}遍: 英语 {e['ok']}/{e['n']}  日语 {j['ok']}/{j['n']}  "
                      f"错译 {e['bad']+j['bad']}  漏译 {e['miss']+j['miss']}  "
                      f"中位 {one['lat']}ms  超长输出 {len(one['long'])}", flush=True)
        finally:
            tr.close()
        res[label] = {"sampling": sampling, "max_tokens": mt, "runs": runs}
        time.sleep(1)

    print("\n" + "#" * 88)
    print("# 汇总")
    print("#" * 88)
    for label, rec in res.items():
        runs = rec["runs"]
        en = [r["groups"]["英语"]["ok"] for r in runs]
        ja = [r["groups"]["日语"]["ok"] for r in runs]
        lat = [r["lat"] for r in runs]
        print(f"{label:14s} 英语 {en}  日语 {ja}  中位 {lat}ms")

    # 稳定性：多遍之间译文不一致的句子数
    for label, rec in res.items():
        runs = rec["runs"]
        if len(runs) < 2:
            continue
        diff = total = 0
        for grp in ("英语", "日语", "用户"):
            for i in range(len(runs[0]["groups"][grp]["rows"])):
                vals = {r["groups"][grp]["rows"][i]["zh"] for r in runs}
                total += 1
                if len(vals) > 1:
                    diff += 1
        print(f"{label}: {diff}/{total} 句在重复运行间译文不同（{(1-diff/total)*100:.0f}% 稳定）")

    out = os.path.join(TMP, "_bench_hy3.json")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n" + "#" * 88)
    print("# 逐句对照（A 现行 / B 官方首遍）")
    print("#" * 88)
    a = res["A 现行MT2参数"]["runs"][0]["groups"]
    b = res["B 官方全套"]["runs"][0]["groups"]
    for grp in ("英语", "日语", "用户"):
        print(f"\n===== {grp}")
        for ra, rb in zip(a[grp]["rows"], b[grp]["rows"]):
            mark = "  " if ra["zh"] == rb["zh"] else "≠ "
            print(f"{mark}[{ra['tag']:6s}] {ra['src'][:50]}")
            print(f"     A {ra['j']:4s} {ra['zh']}")
            print(f"     B {rb['j']:4s} {rb['zh']}")
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    main()
