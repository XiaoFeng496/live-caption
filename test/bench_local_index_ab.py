"""本地 Index-Translate-2B-Q4：多轮上下文 A/B（N=0 单条 user  vs  N=2 多轮 messages）。

动机：live_caption.py 里本地 index 被写死 multiturn=False，理由是「2B 带上下文收益不稳」。
但 bench_local_index_ctx_probe.py 已证明它**认**多轮、且 2 句历史就能把 script 救成处方、几乎零延迟。
本脚本补上净收益口径：同一批语料跑两遍，逐句判分对比。

语料（与既有基线一致）：
  英语 34 / 日语 15   —— 关键词自动判分（OK/MISS/BAD，口径同 bench_index.py）
  用户真实素材 20     —— 无关键词，输出并列对照供人工判

日语默认不进历史（生产行为），故 JA 单独跑一档「--tr-ctx-ja 等效」看会不会退化。
服务端用动态空闲端口，只关自己起的进程，不碰机器上已在跑的服务。
"""
import difflib, importlib.util, json, os, socket, statistics, subprocess, sys, time
import urllib.request as ur

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, os.path.join(HERE, "test"))
from corpus_bridge import EN, JA, USER20  # noqa: E402

_spec = importlib.util.spec_from_file_location("lc", os.path.join(HERE, "live_caption.py"))
lc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lc)
_clean_tr, _untranslated, _has_kana = lc._clean_tr, lc._untranslated, lc._has_kana

IDX_P = "请将以下文本翻译为简体中文，直接输出翻译结果，不要进行任何解释。\n\n{}"
MODEL = "models/Index-Translate-2B-Q4_K_M.gguf"
op = ur.build_opener(ur.ProxyHandler({}))

with socket.socket() as sk:
    sk.bind(("127.0.0.1", 0))
    PORT = sk.getsockname()[1]

proc = subprocess.Popen(["E:/llama/llama-server.exe", "-m", MODEL, "-ngl", "99",
                         "--port", str(PORT), "-c", "2048", "--no-webui", "--log-disable",
                         "-np", "1"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def wait(limit=180):
    t0 = time.time()
    while time.time() - t0 < limit:
        try:
            with op.open(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


def post(msgs, max_tokens=160):
    body = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0.0,
            "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
    t = time.time()
    req = ur.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                     data=json.dumps(body).encode(),
                     headers={"Content-Type": "application/json"})
    with op.open(req, timeout=180) as r:
        out = json.loads(r.read().decode())
    return out["choices"][0]["message"]["content"], (time.time() - t) * 1000


def judge(zh, want, forbid):
    if not want:
        return "?"
    if any(w in zh for w in want.split("|")):
        return "OK"
    if forbid and any(f in zh for f in forbid.split("|")):
        return "BAD"
    return "MISS"


def clean(x):
    return (x or "").strip()


def run_stream(cases, use_ctx, hist_ja=False, depth=2):
    """按生产形状跑一串句流：use_ctx=False → 单条 user；True → 历史最多 depth 句走多轮。"""
    hist, rows, lat = [], [], []
    for c in cases:
        src = c[0] if isinstance(c, tuple) and len(c) >= 2 else c
        tag = c[1] if isinstance(c, tuple) and len(c) >= 2 else src[:8]
        want = c[2] if len(c) > 2 else ""
        forbid = c[3] if len(c) > 3 else ""
        msgs = []
        if use_ctx:
            for s, z in hist[-depth:]:
                msgs.append({"role": "user", "content": IDX_P.format(s)})
                msgs.append({"role": "assistant", "content": z})
        msgs.append({"role": "user", "content": IDX_P.format(src)})
        zh, ms = post(msgs)
        zh = _clean_tr(zh)
        lat.append(ms)
        echo = max([difflib.SequenceMatcher(None, zh, z).ratio()
                    for _, z in hist[-depth:] if z] or [0.0]) if use_ctx else 0.0
        rows.append({"tag": tag, "src": src, "zh": zh, "j": judge(zh, want, forbid),
                     "ms": round(ms), "echo": round(echo, 2)})
        if zh and not _untranslated(zh, src) and len(src) <= 200 and (hist_ja or not _has_kana(src)):
            hist.append((src, zh))
    n = sum(1 for r in rows if r["j"] != "?")
    st = {"ok": sum(1 for r in rows if r["j"] == "OK"),
          "miss": sum(1 for r in rows if r["j"] == "MISS"),
          "bad": sum(1 for r in rows if r["j"] == "BAD"), "n": n,
          "lat": round(statistics.median(lat)), "maxlat": round(max(lat)),
          "echo_max": max((r["echo"] for r in rows), default=0), "rows": rows}
    return st


try:
    if not wait():
        raise SystemExit("server 没起来")
    post([{"role": "user", "content": IDX_P.format("こんにちは")}], 64)   # 预热
    out = {}

    def one(label, cases, use_ctx, hist_ja=False, show=False):
        st = run_stream(cases, use_ctx, hist_ja)
        out[label] = st
        print(f"  {label:22s} {st['ok']:2d}/{st['n']:2d} 错译{st['bad']:2d} "
              f"中位{st['lat']:3d}ms 峰值{st['maxlat']:3d}ms 复述max {st['echo_max']:.2f}")
        if show:
            for r in st["rows"]:
                print(f"    [{r['tag']:6s}][{r['j']:4s}] {r['zh'] or '(空)'}")
        return st

    print("=" * 96)
    print("一、英语 34（自动判分）")
    print("=" * 96)
    enc0 = one("EN N=0", EN, False)
    enc2 = one("EN N=2 多轮", EN, True)

    print()
    print("英语文档逐句差异：")
    diff = 0
    for a, b in zip(enc0["rows"], enc2["rows"]):
        if a["zh"] != b["zh"]:
            diff += 1
            mark = "" if a["j"] == b["j"] else f"   {a['j']}→{b['j']}"
            print(f"  [{a['tag']:6s}]{mark}")
            print(f"    src {a['src'][:70]}")
            print(f"    N0  {a['zh']}")
            print(f"    N2  {b['zh']}")
    print(f"  => 34 句里 {diff} 句译文不同")
    print("  N=2 复述率最高 3 句（>0.55 即判为复述上文）：")
    for r in sorted(enc2["rows"], key=lambda x: -x["echo"])[:3]:
        print(f"    {r['echo']:.2f}  {r['src'][:50]} → {r['zh']}")

    print()
    print("=" * 96)
    print("二、日语 15")
    print("=" * 96)
    ja0 = one("JA N=0", JA, False)
    ja2 = one("JA N=2（--tr-ctx-ja 等效）", JA, True, hist_ja=True)
    jadiff = [(a, b) for a, b in zip(ja0["rows"], ja2["rows"]) if a["zh"] != b["zh"]]
    for a, b in jadiff:
        print(f"  [{a['tag']:6s}] {a['j']}→{b['j']}")
        print(f"    src {a['src'][:60]}")
        print(f"    N0  {a['zh']}")
        print(f"    N2  {b['zh']}")
    print(f"  => 15 句里 {len(jadiff)} 句不同")

    print()
    print("=" * 96)
    print("三、用户真实素材 20（无关键词，人工判；逐句并列）")
    print("=" * 96)
    u0 = run_stream([(c[1], c[0], "", "") for c in USER20], False)
    u2 = run_stream([(c[1], c[0], "", "") for c in USER20], True)
    out["USER N=0"], out["USER N=2"] = u0, u2
    print(f"  N=0 中位 {u0['lat']}ms 峰值 {u0['maxlat']}ms | "
          f"N=2 中位 {u2['lat']}ms 峰值 {u2['maxlat']}ms 复述max {u2['echo_max']:.2f}\n")
    udiff = 0
    for a, b in zip(u0["rows"], u2["rows"]):
        same = a["zh"] == b["zh"]
        if not same:
            udiff += 1
        print(f"  [{a['tag']:4s}] {'相同' if same else '不同'}  {a['src'][:88]}")
        print(f"        N0  {a['zh'] or '(空)'}")
        if not same:
            print(f"        N2  {b['zh'] or '(空)'}")
    print(f"\n  => 20 句里 {udiff} 句不同")

    json.dump(out, open(os.path.join(HERE, "_tmp", "_bench_local_index_ab.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n结果已写入 _tmp/_bench_local_index_ab.json")
finally:
    proc.terminate()
