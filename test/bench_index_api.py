"""Index-Translate-35B-A3B（B站官方免费公网 API）跑 bench_index.py 的同一套语料。

语料与判定逻辑直接复用 bench_index.py（EN 34 / JA 15 / USER20），
保证与历史结果（Index-2B 本地 Q4、Hy-MT2-1.8B）严格可比。

用法: python test/bench_index_api.py
输出: _tmp/_bench_index_api.json
"""
import importlib.util, os, sys, json, time, urllib.request as ur, statistics

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(HERE, "_tmp")
os.makedirs(TMP, exist_ok=True)

# 复用同一份语料与判分函数
_spec = importlib.util.spec_from_file_location("bi", os.path.join(HERE, "test", "bench_index.py"))
bi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bi)
EN, JA, USER20 = bi.EN, bi.JA, bi.USER20
judge, _clean_tr, _untranslated = bi.judge, bi._clean_tr, bi._untranslated
IDX_P, IDX_CTX = bi.IDX_P, bi.IDX_CTX

API = "https://index-translate.bilibili.com/v1/chat/completions"
MODEL = "Index-Translate-35B-A3B"
op = ur.build_opener(ur.ProxyHandler({}))


def post(prompt, max_tokens=160):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0, "max_tokens": max_tokens}
    req = ur.Request(API, data=json.dumps(body).encode(),
                     headers={"Content-Type": "application/json",
                              "User-Agent": "Index-Translate-Client/1.0"})
    t = time.time()
    with op.open(req, timeout=180) as r:
        out = json.loads(r.read().decode())
    ms = (time.time() - t) * 1000
    u = out.get("usage") or {}
    return out["choices"][0]["message"]["content"], ms, u.get("completion_tokens", 0)


def run(cases, fn):
    st = {"ok": 0, "miss": 0, "bad": 0, "n": 0}
    lat, rows = [], []
    for src, tag, want, forbid in cases:
        zh, ms, ct = fn(src)
        lat.append(ms)
        j = judge(zh, want, forbid)
        if want:
            st["n"] += 1
            st[{"OK": "ok", "MISS": "miss", "BAD": "bad"}[j]] += 1
        rows.append({"src": src, "tag": tag, "zh": zh, "j": j, "ms": round(ms)})
    return {"ok": st["ok"], "miss": st["miss"], "bad": st["bad"], "n": st["n"],
            "lat": round(statistics.median(lat)), "rows": rows}


def main():
    print("=" * 92)
    print(f"### {MODEL}（官方免费 API，单条 user，与 bench_index 同语料）")
    print("=" * 92, flush=True)

    raw, ms, ct = post(IDX_P.format("The build is failing on the latest commit."), 512)
    print(f"探针 out={ct}tok {ms:.0f}ms -> {raw.strip()[:120]}\n", flush=True)

    res = {}
    for name, cases in (("英语", EN), ("日语", JA)):
        print(f"-- {name} --", flush=True)
        r = run(cases, lambda s: post(IDX_P.format(s)))
        for x in r["rows"]:
            print(f"  [{x['tag']:6s}][{x['j']:4s}] {x['zh'] or '(空)'}")
        print(f"  => {r['ok']}/{r['n']}  错译 {r['bad']}  延迟 {r['lat']}ms", flush=True)
        res[name] = r

    print("\n-- 用户素材（无上下文）--", flush=True)
    r = run([(c[1], c[0], "", "") for c in USER20],
            lambda s: post(IDX_P.format(s)))
    for x in r["rows"]:
        print(f"  [{x['tag']:4s}] {x['zh'] or '(空)'}")
    res["用户无ctx"] = r

    print("\n-- 用户素材（带前两句译文）--", flush=True)
    hist, rows = [], []
    for cid, src in USER20:
        ctx = "「" + "」「".join(z for _, z in hist[-2:]) + "」" if hist else ""
        prompt = IDX_CTX.format(ctx, src) if ctx else IDX_P.format(src)
        zh, ms, ct = post(prompt)
        zh = _clean_tr(zh)
        rows.append({"src": src, "tag": cid, "zh": zh, "j": "", "ms": round(ms)})
        print(f"  [{cid:4s}] {zh or '(空)'}")
        if zh and not _untranslated(zh, src):
            hist.append((src, zh))
    res["用户带ctx"] = {"rows": rows, "lat": round(statistics.median([r["ms"] for r in rows])),
                        "ok": 0, "n": 0, "bad": 0}

    with open(os.path.join(TMP, "_bench_index_api.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    print("\n\n" + "#" * 92)
    print("# 汇总（英语 34 / 日语 15，自动判定）")
    print("#" * 92)
    try:
        old = json.load(open(os.path.join(TMP, "_bench_index.json"), encoding="utf-8"))
        o2 = old["Index-Translate-2B"]
        cands = [("Index-35B-A3B (API)", res["英语"], res["日语"]),
                 ("Index-2B (本地Q4)", o2["英语"], o2["日语"]),
                 ("Hy 无ctx", old["Hy-MT2-1.8B"]["无ctx"]["英语"], old["Hy-MT2-1.8B"]["无ctx"]["日语"]),
                 ("Hy 有ctx", old["Hy-MT2-1.8B"]["有ctx"]["英语"], old["Hy-MT2-1.8B"]["有ctx"]["日语"])]
    except Exception as e:
        print("基线读取失败:", e)
        cands = [("Index-35B-A3B (API)", res["英语"], res["日语"])]
    for lbl, e, jq in cands:
        print(f"{lbl:22s} 英语 {e['ok']:2d}/{e['n']} ({e['ok']/e['n']*100:3.0f}%)   "
              f"日语 {jq['ok']:2d}/{jq['n']} ({jq['ok']/jq['n']*100:3.0f}%)   "
              f"错译 {e['bad']+jq['bad']}  延迟 {e.get('lat','-')}ms")
    print("\n结果已写入 _tmp/_bench_index_api.json")


if __name__ == "__main__":
    main()
