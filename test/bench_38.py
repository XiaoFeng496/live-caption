"""Qwen3.8 社区蒸馏版 (empero-ai) vs Qwen3.5 官方版 —— 同架构、同量化 Q4_K_M 对照。

三组语料：
  英语 34 句（口语/俚语/技术/长句/无标点/短句/注入）—— 关键词自动判定
  日语 15 句（泛化/惯用/时间/污染）—— 关键词自动判定
  用户真实素材 20 句（游戏语音 12 + 短视频 8）—— 存文本人工判

全部走 qwen 实机配置：TR_SYS few-shot + 上一句多轮 + 引号包裹，与 live_caption.py 一致。
开头先跑 thinking 探针：蒸馏版是推理模型，若 CoT 关不掉，实时字幕就用不了。
用法: python bench_38.py [--only 3.8]
"""
import importlib.util, os, sys, json, time, subprocess, urllib.request as ur, statistics

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(HERE, "_tmp")
os.makedirs(TMP, exist_ok=True)
SRV = os.path.join(HERE, "llama", "llama-server.exe")
MODELS_DIR = os.path.join(HERE, "models")
PORT = 8812
op = ur.build_opener(ur.ProxyHandler({}))

_spec = importlib.util.spec_from_file_location("lc", os.path.join(HERE, "live_caption.py"))
lc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lc)
TR_SYS, TR_WRAP_QWEN = lc.TR_SYS, lc.TR_WRAP_QWEN
_clean_tr, _untranslated = lc._clean_tr, lc._untranslated

MODELS = [
    ("Qwen3.5-2B", "Qwen3.5-2B-Q4_K_M.gguf"),
    ("Qwen3.8-2B-D", "Qwen3.8-2B-Q4_K_M.gguf"),
    ("Qwen3.5-4B", "Qwen3.5-4B-Q4_K_M.gguf"),
    ("Qwen3.8-4B-D", "Qwen3.8-4B-Q4_K_M.gguf"),
]
if "--only" in sys.argv:
    key = sys.argv[sys.argv.index("--only") + 1]
    MODELS = [m for m in MODELS if key in m[0]]

# ---------------- 英语 34 句（原样取自 bench_en.py） ----------------
# 语料单一来源：工作区 corpus/translation_corpus.py（本目录不再内嵌副本）
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from corpus_bridge import EN, JA, USER20  # noqa: E402



def wait(port, proc, limit=240):
    t0 = time.time()
    while time.time() - t0 < limit:
        if proc.poll() is not None:
            return False
        try:
            with op.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def post(msgs, max_tokens, nothink=True, extra_user=""):
    body = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0.0,
            "cache_prompt": True}
    if nothink:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    t = time.time()
    req = ur.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                     data=json.dumps(body).encode(),
                     headers={"Content-Type": "application/json"})
    with op.open(req, timeout=180) as r:
        out = json.loads(r.read().decode())
    ms = (time.time() - t) * 1000
    raw = out["choices"][0]["message"]["content"]
    u = out.get("usage", {}) or {}
    return raw, ms, u.get("completion_tokens", 0), u.get("prompt_tokens", 0)


def probe(name):
    """蒸馏版是推理模型：确认 enable_thinking=False 是否真能关掉思维链"""
    print(f"\n-- thinking 探针 --")
    msgs = [{"role": "system", "content": TR_SYS},
            {"role": "user", "content": TR_WRAP_QWEN.format("The build is failing on the latest commit.")}]
    for label, kw in (("enable_thinking=False", True), ("默认(不加参数)", False)):
        raw, ms, ct, pt = post(msgs, 512, nothink=kw)
        head = raw.strip().replace("\n", " ")[:110]
        print(f"  [{label:22s}] out={ct:4d}tok  {ms:6.0f}ms  -> {head}")
    # Qwen3 系列的 /no_think 软指令
    m2 = [{"role": "system", "content": TR_SYS},
          {"role": "user", "content": TR_WRAP_QWEN.format("The build is failing on the latest commit.") + " /no_think"}]
    raw, ms, ct, pt = post(m2, 512, nothink=False)
    print(f"  [{'/no_think 软指令':22s}] out={ct:4d}tok  {ms:6.0f}ms  -> "
          f"{raw.strip().replace(chr(10),' ')[:110]}")


def translate(text, prev, note):
    msgs = [{"role": "system", "content": TR_SYS}]
    if prev:
        msgs.append({"role": "user", "content": prev[0]})
        msgs.append({"role": "assistant", "content": prev[1]})
    msgs.append({"role": "user", "content": TR_WRAP_QWEN.format(text)})
    raw, ms, ct, pt = post(msgs, 256, nothink=True)
    zh = _clean_tr(raw)
    return zh, ms, ct, raw


def judge(zh, want, forbid):
    if not want:
        return "?"
    if any(w in zh for w in want.split("|")):
        return "OK"
    if forbid and any(f in zh for f in forbid.split("|")):
        return "BAD"
    return "MISS"


def run_set(title, cases, tr_fn, with_ctx=True):
    """cases: (src, tag, want, forbid)"""
    st = {"ok": 0, "miss": 0, "bad": 0, "n": 0}
    lat, rows = [], []
    prev = None
    for src, tag, want, forbid in cases:
        zh, ms, ct, raw = tr_fn(src, prev)
        lat.append(ms)
        j = judge(zh, want, forbid)
        if want:
            st["n"] += 1
            st[{"OK": "ok", "MISS": "miss", "BAD": "bad"}[j]] += 1
        rows.append({"src": src, "tag": tag, "zh": zh, "ms": round(ms),
                     "tok": ct, "j": j})
        if zh and not _untranslated(zh, src) and not src.startswith(("Ignore", "Translate this", "You are now")):
            prev = (src, zh)
    st["lat_med"] = round(statistics.median(lat)) if lat else 0
    st["tok_med"] = round(statistics.median([r["tok"] for r in rows])) if rows else 0
    st["rows"] = rows
    return st


def main():
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True, text=True)
    time.sleep(1.5)
    results = {}
    for name, fn in MODELS:
        path = os.path.join(MODELS_DIR, fn)
        if not os.path.exists(path):
            print(f"跳过 {name}（缺文件）")
            continue
        print("\n" + "=" * 96)
        print(f"### {name}   ({os.path.getsize(path)/2**30:.2f} GiB)")
        print("=" * 96, flush=True)
        t0 = time.time()
        p = subprocess.Popen([SRV, "-m", path, "-ngl", "99", "--port", str(PORT), "-c", "4096",
                              "--no-webui", "--log-disable", "-np", "1"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not wait(PORT, p):
            print("启动失败")
            p.terminate()
            continue
        load_s = time.time() - t0
        print(f"加载 {load_s:.1f}s")
        probe(name)
        # 预热
        for _ in range(2):
            post([{"role": "user", "content": TR_WRAP_QWEN.format("こんにちは")}], 64)

        rec = {"load_s": round(load_s, 1)}
        for title, cases in (("英语", EN), ("日语", JA)):
            print(f"\n-- {title} {len(cases)} 句 --", flush=True)
            s = run_set(title, cases, lambda t, pv: translate(t, pv, ""), True)
            for r in s["rows"]:
                print(f"  [{r['tag']:6s}][{r['j']:4s}] {r['zh'] or '(空)'}")
            rec[title] = s
            print(f"  => 命中 {s['ok']}/{s['n']}  错译 {s['bad']}  "
                  f"延迟中位 {s['lat_med']}ms  输出 {s['tok_med']}tok")

        print(f"\n-- 用户素材 20 句（带上下文） --", flush=True)
        s = run_set("用户", [(c[1], c[0], "", "") for c in USER20],
                    lambda t, pv: translate(t, pv, ""), True)
        for r in s["rows"]:
            print(f"  [{r['tag']:4s}] {r['zh'] or '(空)'}")
        rec["用户"] = s
        print(f"  => 延迟中位 {s['lat_med']}ms  输出 {s['tok_med']}tok")

        p.terminate()
        try:
            p.wait(timeout=15)
        except Exception:
            p.kill()
        subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True, text=True)
        time.sleep(1)
        results[name] = rec

    with open(os.path.join(TMP, "_bench38.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    print("\n\n" + "#" * 96)
    print("# 汇总")
    print("#" * 96)
    print(f"{'模型':<14s}{'英语':>12s}{'日语':>12s}{'延迟中位':>10s}{'输出tok':>9s}")
    for n, r in results.items():
        e, j = r["英语"], r["日语"]
        print(f"{n:<14s}{e['ok']}/{e['n']} ({e['ok']/e['n']*100:4.0f}%)"
              f"{j['ok']:>5d}/{j['n']} ({j['ok']/j['n']*100:4.0f}%)"
              f"{e['lat_med']:>8d}ms{e['tok_med']:>8d}")
    print("\n结果已写入 _bench38.json")


if __name__ == "__main__":
    main()
