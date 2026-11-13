"""Index-Translate 三档模型横评：2B / 9B / 35B-A3B（B站官方免费公网 API）。

语料与判分完全复用 bench_index.py（EN 34 / JA 15 / USER20），
因此结果可与本地 Index-2B Q4、Hy-MT2-1.8B 的历史分数直接对照。

跑四组：
  1) 英语 34 / 日语 15 —— 单条 user，自动判分（must/ban）
  2) 用户素材 20 条 无 ctx
  3) 用户素材 20 条 带 ctx（上文拼进 user prompt，历史 bench 的做法）
  4) 用户素材 20 条 带 ctx（多轮 messages：user 原文 / assistant 译文）

用法: python test/bench_index3.py [--models 2B,9B,35B]
输出: _tmp/_bench_api3.json
"""
import argparse, difflib, importlib.util, json, os, statistics, sys, time
import urllib.request as ur

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(HERE, "_tmp")
os.makedirs(TMP, exist_ok=True)

_spec = importlib.util.spec_from_file_location("bi", os.path.join(HERE, "test", "bench_index.py"))
bi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bi)
EN, JA, USER20 = bi.EN, bi.JA, bi.USER20
judge, _clean_tr, _untranslated = bi.judge, bi._clean_tr, bi._untranslated
IDX_P, IDX_CTX = bi.IDX_P, bi.IDX_CTX

API = "https://index-translate.bilibili.com/v1/chat/completions"
MODELS = {"2B": "Index-Translate-2B",
          "9B": "Index-Translate-9B",
          "35B": "Index-Translate-35B-A3B"}
op = ur.build_opener(ur.ProxyHandler({}))


def post(model, msgs, max_tokens=200, tries=3):
    body = {"model": model, "messages": msgs, "temperature": 0.0, "max_tokens": max_tokens}
    data = json.dumps(body).encode()
    last = None
    for i in range(tries):
        req = ur.Request(API, data=data,
                         headers={"Content-Type": "application/json",
                                  "User-Agent": "Index-Translate-Client/1.0"})
        t = time.time()
        try:
            with op.open(req, timeout=180) as r:
                out = json.loads(r.read().decode())
            txt = out["choices"][0]["message"]["content"]
            u = out.get("usage") or {}
            return txt, (time.time() - t) * 1000, u.get("completion_tokens", 0)
        except Exception as e:
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(last)


def echo_rate(zh, hist):
    """输出与上文译文的最高相似度，>0.55 视为在复述上文而不是翻译本句。"""
    best = 0.0
    for _, hz in hist[-2:]:
        if not hz:
            continue
        best = max(best, difflib.SequenceMatcher(None, zh, hz).ratio())
    return best


def run_scored(model, cases):
    st = {"ok": 0, "miss": 0, "bad": 0, "n": 0}
    lat, rows = [], []
    for src, tag, want, forbid in cases:
        zh, ms, ct = post(model, [{"role": "user", "content": IDX_P.format(src)}])
        lat.append(ms)
        j = judge(zh, want, forbid)
        if want:
            st["n"] += 1
            st[{"OK": "ok", "MISS": "miss", "BAD": "bad"}[j]] += 1
        rows.append({"src": src, "tag": tag, "zh": zh, "j": j, "ms": round(ms), "tok": ct})
    return {"ok": st["ok"], "miss": st["miss"], "bad": st["bad"], "n": st["n"],
            "lat": round(statistics.median(lat)), "rows": rows}


def run_user(model, mode):
    """mode: none / ctx_prompt / ctx_multi"""
    hist, rows = [], []
    for cid, src in USER20:
        if mode == "none" or not hist:
            msgs = [{"role": "user", "content": IDX_P.format(src)}]
        elif mode == "ctx_prompt":
            ctx = "「" + "」「".join(z for _, z in hist[-2:]) + "」"
            msgs = [{"role": "user", "content": IDX_CTX.format(ctx, src)}]
        else:  # ctx_multi
            msgs = []
            for s, z in hist[-2:]:
                msgs.append({"role": "user", "content": IDX_P.format(s)})
                msgs.append({"role": "assistant", "content": z})
            msgs.append({"role": "user", "content": IDX_P.format(src)})
        zh, ms, ct = post(model, msgs)
        zh = _clean_tr(zh)
        er = echo_rate(zh, hist) if mode != "none" else 0.0
        rows.append({"src": src, "tag": cid, "zh": zh, "ms": round(ms), "tok": ct,
                     "echo": round(er, 2), "echoed": er > 0.55})
        if zh and not _untranslated(zh, src):
            hist.append((src, zh))
    lat = round(statistics.median([r["ms"] for r in rows]))
    return {"rows": rows, "lat": lat, "ok": 0, "n": 0, "bad": 0,
            "echoed": sum(1 for r in rows if r["echoed"]),
            "tok": round(sum(r["tok"] for r in rows) / len(rows), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="2B,9B,35B")
    ap.add_argument("--out", default="_bench_api3.json")
    a = ap.parse_args()
    picks = [m.strip() for m in a.models.split(",") if m.strip()]

    out_path = os.path.join(TMP, a.out)
    allres = {}
    if os.path.exists(out_path):
        try:
            allres = json.load(open(out_path, encoding="utf-8"))
        except Exception:
            allres = {}

    for key in picks:
        model = MODELS[key]
        print("=" * 96)
        print(f"### {key}  ({model})")
        print("=" * 96, flush=True)
        res = {}
        try:
            raw, ms, ct = post(model, [{"role": "user", "content": IDX_P.format("Hello there.")}], 256)
            print(f"探针 {ct}tok {ms:.0f}ms -> {raw.strip()[:80]}\n", flush=True)
        except Exception as e:
            print("探针失败，跳过：", e, flush=True)
            continue

        for name, cases in (("英语", EN), ("日语", JA)):
            print(f"-- {name} --", flush=True)
            r = run_scored(model, cases)
            for x in r["rows"]:
                if x["j"] != "OK":
                    print(f"  [{x['tag']:6s}][{x['j']:4s}] {x['zh'] or '(空)'}")
            print(f"  => {r['ok']}/{r['n']}  错译 {r['bad']}  延迟 {r['lat']}ms", flush=True)
            res[name] = r

        for mode, label in (("none", "无ctx"), ("ctx_prompt", "带ctx-拼prompt"),
                            ("ctx_multi", "带ctx-多轮")):
            print(f"\n-- 用户素材（{label}）--", flush=True)
            r = run_user(model, mode)
            print(f"  延迟 {r['lat']}ms  平均 {r['tok']} tok  复述上文 {r['echoed']}/20")
            if mode != "none":
                for x in r["rows"]:
                    if x["echoed"]:
                        print(f"  [复述 {x['echo']}] {x['tag']}: {x['zh'][:70]}")
            res[label] = r
            print(flush=True)

        allres[key] = res
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(allres, f, ensure_ascii=False, indent=1)

    # ---- 汇总 ----
    print("\n" + "#" * 96)
    print("# 汇总")
    print("#" * 96)
    hdr = f"{'模型':16s} {'英语34':>10s} {'日语15':>10s} {'错译':>4s} {'EN/JA延迟':>12s}"
    print(hdr)
    for key in ("2B", "9B", "35B"):
        r = allres.get(key)
        if not r:
            continue
        e, jq = r["英语"], r["日语"]
        print(f"Index-{key:10s} {e['ok']:2d}/{e['n']} ({e['ok']/e['n']*100:3.0f}%) "
              f"{jq['ok']:2d}/{jq['n']} ({jq['ok']/jq['n']*100:3.0f}%) "
              f"{e['bad']+jq['bad']:4d} {e['lat']:5d}/{jq['lat']:<5d}ms")

    print()
    hdr2 = f"{'模型':10s} {'无ctx延迟':>10s} {'带ctx-拼prompt':>16s} {'带ctx-多轮':>18s}"
    print(hdr2)
    for key in ("2B", "9B", "35B"):
        r = allres.get(key)
        if not r:
            continue
        print(f"Index-{key:5s} "
              f"{r['无ctx']['lat']:8d}ms "
              f"{r['带ctx-拼prompt']['lat']:9d}ms(复述{r['带ctx-拼prompt']['echoed']:2d}) "
              f"{r['带ctx-多轮']['lat']:10d}ms(复述{r['带ctx-多轮']['echoed']:2d})")

    print(f"\n明细已写入 {out_path}")


if __name__ == "__main__":
    main()
