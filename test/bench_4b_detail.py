"""Qwen3.5-4B vs Qwen3.8-4B-Distill 细粒度对照（只留一个的决策依据）。

比 bench_38 更细的地方：
  1. 每句跑多遍（英语/日语 3 遍，真实素材 2 遍）—— temperature=0 仍会因 KV 复用抖动
  2. 按类别（口语/俚语/技术/长句/短句/无标点）分别统计，而不是只给总分
  3. 失败模式分类：空输出 / 英文泄漏 / 复读上一句 / 退化重复 / 拒答
  4. 延迟 p50/p90、输出 token 中位（啰嗦会拖慢字幕）
  5. 真实素材把每句的多遍输出全部留存，人工判分

用法: python bench_4b_detail.py
"""
import importlib.util, os, re, sys, json, time, subprocess, statistics
import urllib.request as ur

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(HERE, "_tmp")
os.makedirs(TMP, exist_ok=True)
SRV = os.path.join(HERE, "llama", "llama-server.exe")
MD = os.path.join(HERE, "models")
PORT = 8821
op = ur.build_opener(ur.ProxyHandler({}))

_spec = importlib.util.spec_from_file_location("lc", os.path.join(HERE, "live_caption.py"))
lc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lc)
TR_SYS, TR_WRAP_QWEN = lc.TR_SYS, lc.TR_WRAP_QWEN
_clean_tr, _untranslated = lc._clean_tr, lc._untranslated

MODELS = [("Qwen3.5-4B", "Qwen3.5-4B-Q4_K_M.gguf"),
          ("Qwen3.8-4B-D", "Qwen3.8-4B-Q4_K_M.gguf")]

# 语料单一来源：工作区 corpus/translation_corpus.py（本目录不再内嵌副本）
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from corpus_bridge import EN, JA, USER20  # noqa: E402


CJK = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]")
LATIN = re.compile(r"[A-Za-z]")
DEGEN = re.compile(r"(.{2,10})\1{2,}")


def vram():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip().splitlines()[0]
    return int(o)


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


def post(msgs, max_tokens=256):
    body = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0.0,
            "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
    t = time.time()
    req = ur.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with op.open(req, timeout=180) as r:
        out = json.loads(r.read().decode())
    ms = (time.time() - t) * 1000
    raw = out["choices"][0]["message"]["content"]
    u = out.get("usage", {}) or {}
    return raw, ms, u.get("completion_tokens", 0)


def translate(text, prev):
    msgs = [{"role": "system", "content": TR_SYS}]
    if prev:
        msgs.append({"role": "user", "content": prev[0]})
        msgs.append({"role": "assistant", "content": prev[1]})
    msgs.append({"role": "user", "content": TR_WRAP_QWEN.format(text)})
    raw, ms, ct = post(msgs)
    return _clean_tr(raw), ms, ct


def flag(zh, src, prev_zh):
    """失败模式分类（与质量无关的那几类）"""
    f = []
    if not zh:
        f.append("空")
        return f
    if prev_zh and zh.strip() == prev_zh.strip():
        f.append("复读上句")
    if _untranslated(zh, src):
        f.append("英文泄漏")
    if DEGEN.search(zh):
        f.append("退化重复")
    if not CJK.search(zh):
        f.append("无中文")
    return f


def judge(zh, want, forbid):
    if not want:
        return "?"
    if any(w in zh for w in want.split("|")):
        return "OK"
    if forbid and any(f in zh for f in forbid.split("|")):
        return "BAD"
    return "MISS"


def run_cases(cases, passes, with_ctx=True):
    prev = None
    rows = []
    for c in cases:
        src, tag = c[0], c[1]
        want, forbid = (c[2], c[3]) if len(c) > 2 else ("", "")
        outs, lats, toks, js, flags = [], [], [], [], []
        for _ in range(passes):
            zh, ms, ct = translate(src, prev if with_ctx else None)
            outs.append(zh)
            lats.append(ms)
            toks.append(ct)
            js.append(judge(zh, want, forbid))
            flags.extend(flag(zh, src, prev[1] if prev else None))
        if with_ctx:
            ok_out = next((o for o in outs if o and not _untranslated(o, src)), None)
            if ok_out:
                prev = (src, ok_out)
        # 多数票：3 遍取 ≥2，2 遍取 ≥1（2 遍平票按 OK 记）
        ok = js.count("OK")
        rows.append({"src": src, "tag": tag, "want": want, "forbid": forbid,
                     "outs": outs, "js": js, "flags": sorted(set(flags)),
                     "ok_votes": ok, "ms": round(statistics.median(lats)),
                     "tok": round(statistics.median(toks)),
                     "stable": len(set(outs)) == 1})
    return rows


def summarize(rows):
    n = len(rows)
    ok_any = sum(1 for r in rows if r["ok_votes"] > 0)          # 至少一遍对
    ok_all = sum(1 for r in rows if r["ok_votes"] == len(r["js"]))  # 每遍都对
    stable = sum(1 for r in rows if r["stable"])
    bad = sum(1 for r in rows if "BAD" in r["js"])
    flags = {}
    for r in rows:
        for f in r["flags"]:
            flags[f] = flags.get(f, 0) + 1
    lat = [r["ms"] for r in rows]
    by_tag = {}
    for r in rows:
        t = r["tag"]
        d = by_tag.setdefault(t, [0, 0])
        d[0] += 1 if r["ok_votes"] > 0 else 0
        d[1] += 1
    return {"n": n, "ok_any": ok_any, "ok_all": ok_all, "stable": stable, "bad": bad,
            "flags": flags, "lat_med": round(statistics.median(lat)),
            "lat_p90": round(sorted(lat)[int(len(lat) * 0.9) - 1]),
            "by_tag": by_tag, "rows": rows}


def run_model(name, fn, base_vram):
    path = os.path.join(MD, fn)
    print("\n" + "=" * 100)
    print(f"### {name}  ({os.path.getsize(path)/2**30:.2f} GiB)")
    print("=" * 100, flush=True)
    t0 = time.time()
    p = subprocess.Popen([SRV, "-m", path, "-ngl", "99", "--port", str(PORT), "-c", "4096",
                          "--no-webui", "--log-disable", "-np", "1"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not wait(PORT, p):
        print("启动失败")
        p.terminate()
        return None
    load_s = time.time() - t0
    vram_mib = vram() - base_vram
    print(f"加载 {load_s:.1f}s  显存占用 {vram_mib} MiB", flush=True)

    # thinking 探针
    raw, ms, ct = post([{"role": "system", "content": TR_SYS},
                        {"role": "user", "content": TR_WRAP_QWEN.format("こんにちは")}], 512)
    print(f"thinking 探针：{ct} tok / {ms:.0f}ms -> {raw.strip()[:60]!r}")
    for _ in range(2):
        post([{"role": "user", "content": TR_WRAP_QWEN.format("こんにちは")}], 64)

    rec = {"load_s": round(load_s, 1), "vram": vram_mib, "probe_tok": ct}
    print("\n-- 英语 34 句 ×3 遍（带上下文） --", flush=True)
    rec["en"] = summarize(run_cases(EN, 3, True))
    print("\n-- 日语 15 句 ×3 遍（带上下文） --", flush=True)
    rec["ja"] = summarize(run_cases(JA, 3, True))
    print("\n-- 英语 34 句 ×2 遍（无上下文） --", flush=True)
    rec["en_noctx"] = summarize(run_cases(EN, 2, False))
    print("-- 真实素材 20 句 ×2 遍（带上下文） --", flush=True)
    rec["user"] = summarize(run_cases([(txt, k, "", "") for k, txt in USER20], 2, True))
    p.terminate()
    try:
        p.wait(timeout=15)
    except Exception:
        p.kill()
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
    time.sleep(1)
    return rec


def main():
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
    time.sleep(1.5)
    base = vram()
    print(f"空载显存 {base} MiB")
    results = {}
    for name, fn in MODELS:
        if not os.path.exists(os.path.join(MD, fn)):
            print(f"缺少 {fn}")
            continue
        results[name] = run_model(name, fn, base)

    with open(os.path.join(TMP, "_bench_4b_detail.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("\n结果写入 _tmp/_bench_4b_detail.json")


if __name__ == "__main__":
    main()
