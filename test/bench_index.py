"""Index-Translate-2B（B站 Index 团队，专业翻译模型）vs Hy-MT2-1.8B（现役）

三组语料：英语 34 / 日语 15 / 用户真实素材 20（与 bench_38.py 完全一致）。
  Hy  走现有实机配置 style=v3（日英分流 + 英语带两句译文上下文）
  Idx 走官方 prompt：单条 user、无 system、enable_thinking=False
  Idx+ 额外把最近两句译文拼进 user 开头（官方没有上下文机制，试能不能救）
用法: python bench_index.py
"""
import importlib.util, os, sys, json, time, subprocess, urllib.request as ur, statistics

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(HERE, "_tmp")
os.makedirs(TMP, exist_ok=True)
SRV = os.path.join(HERE, "llama", "llama-server.exe")
MODELS_DIR = os.path.join(HERE, "models")
PORT = 8814
op = ur.build_opener(ur.ProxyHandler({}))

_spec = importlib.util.spec_from_file_location("lc", os.path.join(HERE, "live_caption.py"))
lc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lc)
_clean_tr, _untranslated = lc._clean_tr, lc._untranslated

HY = os.path.join(MODELS_DIR, "Hy-MT2-1.8B-Q4_K_M.gguf")
IDX = os.path.join(MODELS_DIR, "Index-Translate-2B-Q4_K_M.gguf")

# Index 官方标准 prompt（--source auto，省略源语言）
IDX_P = "请将以下文本翻译为简体中文，直接输出翻译结果，不要进行任何解释。\n\n{}"
IDX_CTX = ("请将以下文本翻译为简体中文，直接输出翻译结果，不要进行任何解释。\n"
           "上文译文（仅供保持术语、人称和语气一致，不要翻译也不要重复）：{}\n\n{}")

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


def post(msgs, max_tokens=160):
    body = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0.0,
            "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
    t = time.time()
    req = ur.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                     data=json.dumps(body).encode(),
                     headers={"Content-Type": "application/json"})
    with op.open(req, timeout=180) as r:
        out = json.loads(r.read().decode())
    ms = (time.time() - t) * 1000
    return out["choices"][0]["message"]["content"], ms, (out.get("usage") or {}).get("completion_tokens", 0)


def judge(zh, want, forbid):
    if not want:
        return "?"
    if any(w in zh for w in want.split("|")):
        return "OK"
    if forbid and any(f in zh for f in forbid.split("|")):
        return "BAD"
    return "MISS"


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


def start(path):
    p = subprocess.Popen([SRV, "-m", path, "-ngl", "99", "--port", str(PORT), "-c", "4096",
                          "--no-webui", "--log-disable", "-np", "1"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return p if wait(PORT, p) else None


def stop(p):
    p.terminate()
    try:
        p.wait(timeout=15)
    except Exception:
        p.kill()
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
    time.sleep(1)


def main():
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
    time.sleep(1.5)
    res = {}

    # ---------- Index-Translate-2B ----------
    print("=" * 92)
    print("### Index-Translate-2B（官方 prompt，单条 user）")
    print("=" * 92, flush=True)
    p = start(IDX)
    if not p:
        print("启动失败")
        return
    raw, ms, ct = post([{"role": "user", "content": IDX_P.format("The build is failing on the latest commit.")}], 512)
    print(f"探针 out={ct}tok {ms:.0f}ms -> {raw.strip()[:120]}\n")
    post([{"role": "user", "content": IDX_P.format("こんにちは")}], 64)

    idx = {}
    for name, cases in (("英语", EN), ("日语", JA)):
        print(f"-- {name} --", flush=True)
        r = run(cases, lambda s: post([{"role": "user", "content": IDX_P.format(s)}]))
        for x in r["rows"]:
            print(f"  [{x['tag']:6s}][{x['j']:4s}] {x['zh'] or '(空)'}")
        print(f"  => {r['ok']}/{r['n']}  错译 {r['bad']}  延迟 {r['lat']}ms")
        idx[name] = r

    # 用户素材：无上下文 / 带上下文两版
    print("\n-- 用户素材（无上下文）--", flush=True)
    r = run([(c[1], c[0], "", "") for c in USER20],
            lambda s: post([{"role": "user", "content": IDX_P.format(s)}]))
    for x in r["rows"]:
        print(f"  [{x['tag']:4s}] {x['zh'] or '(空)'}")
    idx["用户无ctx"] = r

    print("\n-- 用户素材（带前两句译文）--", flush=True)
    hist = []
    rows = []
    for cid, src in USER20:
        ctx = "「" + "」「".join(z for _, z in hist[-2:]) + "」" if hist else ""
        prompt = IDX_CTX.format(ctx, src) if ctx else IDX_P.format(src)
        zh, ms, ct = post([{"role": "user", "content": prompt}])
        zh = _clean_tr(zh)
        rows.append({"src": src, "tag": cid, "zh": zh, "j": "", "ms": round(ms)})
        print(f"  [{cid:4s}] {zh or '(空)'}")
        if zh and not _untranslated(zh, src):
            hist.append((src, zh))
    idx["用户带ctx"] = {"rows": rows, "lat": round(statistics.median([r["ms"] for r in rows])), "ok": 0, "n": 0, "bad": 0}
    print(f"  => 延迟 {idx['用户带ctx']['lat']}ms")
    stop(p)
    res["Index-Translate-2B"] = idx

    # ---------- Hy-MT2-1.8B 基线（v3 实机配置） ----------
    print("\n" + "=" * 92)
    print("### Hy-MT2-1.8B（v3，现役配置）")
    print("=" * 92, flush=True)
    hy = {}
    for ctx_on in (False, True):
        tag = "有ctx" if ctx_on else "无ctx"
        # Translator 自己起 server（8815），避免和 Index 的 8814 抢显存
        tr = lc.Translator(SRV, HY, port=8815, ctx=2048, use_context=ctx_on,
                           timeout=90.0, max_tokens=160, style="v3")
        tr.warmup()
        print(f"\n-- {tag} --", flush=True)
        hy[tag] = {}
        for name, cases in (("英语", EN), ("日语", JA)):
            st = {"ok": 0, "miss": 0, "bad": 0, "n": 0}
            rows0 = []
            for src, t2, want, forbid in cases:
                zh = tr.translate(src)
                j = judge(zh, want, forbid)
                if want:
                    st["n"] += 1
                    st[{"OK": "ok", "MISS": "miss", "BAD": "bad"}[j]] += 1
                rows0.append({"src": src, "zh": zh, "j": j})
            st["rows"] = rows0
            print(f"  {name}: {st['ok']}/{st['n']}  错译 {st['bad']}")
            hy[tag][name] = st
        rows0 = []
        for cid, src in USER20:
            zh = tr.translate(src)
            rows0.append({"src": src, "tag": cid, "zh": zh})
            print(f"  [{cid:4s}] {zh or '(空)'}")
        hy[tag]["用户"] = {"rows": rows0}
        tr.close()
        time.sleep(1)
    res["Hy-MT2-1.8B"] = hy

    with open(os.path.join(TMP, "_bench_index.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    print("\n\n" + "#" * 92)
    print("# 汇总（英语 34 / 日语 15，自动判定）")
    print("#" * 92)
    i = res["Index-Translate-2B"]
    for lbl, e, jq in (("Index 官方prompt", i["英语"], i["日语"]),
                       ("Hy 无ctx", res["Hy-MT2-1.8B"]["无ctx"]["英语"], res["Hy-MT2-1.8B"]["无ctx"]["日语"]),
                       ("Hy 有ctx", res["Hy-MT2-1.8B"]["有ctx"]["英语"], res["Hy-MT2-1.8B"]["有ctx"]["日语"])):
        print(f"{lbl:20s} 英语 {e['ok']:2d}/{e['n']} ({e['ok']/e['n']*100:3.0f}%)   "
              f"日语 {jq['ok']:2d}/{jq['n']} ({jq['ok']/jq['n']*100:3.0f}%)")
    print("\n结果已写入 _bench_index.json")


if __name__ == "__main__":
    main()
