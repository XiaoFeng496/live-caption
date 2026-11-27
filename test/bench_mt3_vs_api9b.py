"""Hy-MT3-1.8B（本地） vs Index-Translate-9B（B站在线 API）——按现在线上真实形状对跑。

两边都用 live_caption.Translator，上下文规则完全一致，避免「形状不同」污染结论：
  MT3  : --tr-style v3（英语挂 sys 最近 2 句译文，日语默认不挂）
  API9B: --tr-style index（多轮 messages，最近 2 句，日语默认不挂）

语料：英语 34 / 日语 15（关键词判分）+ 用户真实素材 20（并列输出人工判）。
用法: .venv/Scripts/python.exe test/bench_mt3_vs_api9b.py
"""
import importlib.util, json, os, socket, statistics, sys, time
import urllib.error

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, os.path.join(HERE, "test"))
from corpus_bridge import EN, JA, USER20  # noqa: E402

_spec = importlib.util.spec_from_file_location("lc", os.path.join(HERE, "live_caption.py"))
lc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lc)

SRV = "E:/llama/llama-server.exe"
MT3 = "models/Hy-MT3-1.8B-Q4_K_M.gguf"
API = {"url": "https://index-translate.bilibili.com", "model": "Index-Translate-9B",
       "key": None, "timeout": 30.0}


def judge(zh, want, forbid):
    if not want:
        return "?"
    if any(w in zh for w in want.split("|")):
        return "OK"
    if forbid and any(f in zh for f in forbid.split("|")):
        return "BAD"
    return "MISS"


with socket.socket() as sk:
    sk.bind(("127.0.0.1", 0))
    PORT = sk.getsockname()[1]

print("启动本地 MT3 …", flush=True)
t_mt3 = lc.Translator(SRV, MT3, port=PORT, ctx=2048, use_context=True,
                      style="v3", timeout=90.0, max_tokens=160)
t_api = lc.Translator(None, "", use_context=True, style="index", remote=API)
for t in (t_mt3, t_api):
    t.warmup()

res = {}

try:
    for name, cases in (("英语", EN), ("日语", JA)):
        print("\n" + "=" * 96)
        print(f"### {name} {len(cases)}（OK/MISS/BAD，关键词口径）")
        print("=" * 96, flush=True)
        rec = {}
        for lbl, tr in (("MT3-1.8B", t_mt3), ("API-9B", t_api)):
            tr.hist, tr.prev = [], None          # 每条语料独立起步
            rows, lat, fail = [], [], 0
            for src, tag, want, forbid in cases:
                t0 = time.time()
                try:
                    zh = tr.translate(src)
                except Exception as e:
                    zh, fail = "", fail + 1
                    print(f"  !! {tag} 失败：{type(e).__name__} {str(e)[:80]}", flush=True)
                lat.append((time.time() - t0) * 1000)
                rows.append({"src": src, "tag": tag, "zh": zh,
                             "j": judge(zh, want, forbid), "ms": round(lat[-1])})
            ok = sum(1 for r in rows if r["j"] == "OK")
            miss = sum(1 for r in rows if r["j"] == "MISS")
            bad = sum(1 for r in rows if r["j"] == "BAD")
            rec[lbl] = {"ok": ok, "miss": miss, "bad": bad, "n": len(rows), "fail": fail,
                        "lat": round(statistics.median(lat)), "rows": rows}
            print(f"  {lbl:9s} OK {ok:2d} / MISS {miss:2d} / BAD {bad:2d} / {len(rows)}"
                  f"   中位 {rec[lbl]['lat']}ms  峰值 {round(max(lat))}ms  失败 {fail}", flush=True)
        res[name] = rec

        for a, b in zip(rec["MT3-1.8B"]["rows"], rec["API-9B"]["rows"]):
            if a["j"] != b["j"]:
                print(f"  [{a['tag']:8s}] {a['src'][:62]}")
                print(f"      MT3 {a['j']:4s} {a['zh']}")
                print(f"      API {b['j']:4s} {b['zh']}")

    print("\n" + "=" * 96)
    print("### 用户真实素材 20（并列，人工判）")
    print("=" * 96, flush=True)
    t_mt3.hist, t_mt3.prev = [], None
    t_api.hist, t_api.prev = [], None
    rows = []
    for cid, src in USER20:
        out = {}
        for lbl, tr in (("MT3", t_mt3), ("API9B", t_api)):
            t0 = time.time()
            try:
                zh = tr.translate(src)
            except Exception as e:
                zh = f"(失败 {type(e).__name__})"
            out[lbl] = (zh, round((time.time() - t0) * 1000))
        rows.append({"id": cid, "src": src, "mt3": out["MT3"][0], "api": out["API9B"][0],
                     "ms_mt3": out["MT3"][1], "ms_api": out["API9B"][1]})
        print(f"\n  [{cid}] {src[:92]}")
        print(f"      MT3   {out['MT3'][0] or '(空)'}   ({out['MT3'][1]}ms)")
        print(f"      API   {out['API9B'][0] or '(空)'}   ({out['API9B'][1]}ms)", flush=True)
    res["用户20"] = {"rows": rows,
                     "lat_mt3": round(statistics.median([r["ms_mt3"] for r in rows])),
                     "lat_api": round(statistics.median([r["ms_api"] for r in rows]))}

    json.dump(res, open(os.path.join(HERE, "_tmp", "_bench_mt3_vs_api9b.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n结果已写入 _tmp/_bench_mt3_vs_api9b.json")
finally:
    t_mt3.close()
