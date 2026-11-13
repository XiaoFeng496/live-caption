"""通用 9B 模型做翻译：OmniCoder-9B / Qwen3.5-9B vs Index-Translate-9B。

三组语料与 bench_index.py 完全一致：英语 34 / 日语 15 / 用户真实素材 20。
prompt 也用 Index 官方那条（单条 user、无 system、enable_thinking=False），
这样跟之前 Index 三档的分数可直接对比。

用法: python bench_generic9b.py [模型别名 ...]
"""
import importlib.util, os, sys, json, time, subprocess, urllib.request as ur, statistics

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(HERE, "_tmp")
os.makedirs(TMP, exist_ok=True)

_s = importlib.util.spec_from_file_location("bi", os.path.join(HERE, "test", "bench_index.py"))
bi = importlib.util.module_from_spec(_s)
_s.loader.exec_module(bi)
EN, JA, USER20 = bi.EN, bi.JA, bi.USER20
judge = bi.judge

SRV = r"E:\llama\llama-server.exe"
if not os.path.exists(SRV):
    SRV = os.path.join(HERE, "llama", "llama-server.exe")

MODELS = {
    "omni":   ("OmniCoder-9B-Q4_K_M",     r"D:\models\models\OmniCoder-9B\omnicoder-9b-q4_k_m.gguf"),
    "qwen35": ("Qwen3.5-9B-UD-Q4_K_XL",   r"D:\models\models\Qwen3.5-9B\Qwen3.5-9B-UD-Q4_K_XL.gguf"),
}

P = "请将以下文本翻译为简体中文，直接输出翻译结果，不要进行任何解释。\n\n{}"
PORT = 8821
op = ur.build_opener(ur.ProxyHandler({}))


def wait(proc, limit=300):
    t0 = time.time()
    while time.time() - t0 < limit:
        if proc.poll() is not None:
            return False
        try:
            with op.open(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def post(src, max_tokens=160):
    body = {"messages": [{"role": "user", "content": P.format(src)}],
            "max_tokens": max_tokens, "temperature": 0.0, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    t = time.time()
    req = ur.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                     data=json.dumps(body).encode(),
                     headers={"Content-Type": "application/json"})
    with op.open(req, timeout=180) as r:
        out = json.loads(r.read().decode())
    ms = (time.time() - t) * 1000
    msg = out["choices"][0]["message"]
    return (msg.get("content") or "").strip(), ms, (out.get("usage") or {}).get("completion_tokens", 0)


def run(cases):
    st = {"ok": 0, "miss": 0, "bad": 0, "n": 0}
    lat, rows, empty = [], [], 0
    for src, tag, want, forbid in cases:
        zh, ms, ct = post(src)
        lat.append(ms)
        if not zh:
            empty += 1
        j = judge(zh, want, forbid)
        if want:
            st["n"] += 1
            st[{"OK": "ok", "MISS": "miss", "BAD": "bad"}[j]] += 1
        rows.append({"src": src, "tag": tag, "zh": zh, "j": j, "ms": round(ms), "ct": ct})
    return {"ok": st["ok"], "miss": st["miss"], "bad": st["bad"], "n": st["n"],
            "lat": round(statistics.median(lat)), "empty": empty, "rows": rows}


def stop(p):
    p.terminate()
    try:
        p.wait(timeout=20)
    except Exception:
        p.kill()
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
    time.sleep(2)


def main():
    keys = sys.argv[1:] or list(MODELS)
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
    time.sleep(1.5)
    res = {}
    for k in keys:
        name, path = MODELS[k]
        print("=" * 92)
        print(f"### {name}   （Index 官方 prompt，单条 user，thinking off）")
        print("=" * 92, flush=True)
        t0 = time.time()
        p = subprocess.Popen([SRV, "-m", path, "-ngl", "99", "--port", str(PORT), "-c", "4096",
                              "--no-webui", "--log-disable", "-np", "1"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not wait(p):
            print("启动失败")
            stop(p)
            continue
        print(f"  加载+就绪 {time.time() - t0:.1f}s", flush=True)
        rec = {"load_s": round(time.time() - t0, 1)}
        for grp, cases in (("英语", EN), ("日语", JA)):
            print(f"-- {grp} --", flush=True)
            r = run(cases)
            for x in r["rows"]:
                print(f"  [{x['tag']:6s}][{x['j']:4s}] {x['zh'] or '(空)'}")
            print(f"  => {r['ok']}/{r['n']}  错译 {r['bad']}  中位 {r['lat']}ms", flush=True)
            rec[grp] = r
        print("-- 用户素材 20 --", flush=True)
        r = run([(c[1], c[0], "", "") for c in USER20])
        for x in r["rows"]:
            print(f"  [{x['tag']:4s}] {x['zh'] or '(空)'}")
        print(f"  => 中位 {r['lat']}ms", flush=True)
        rec["用户"] = r
        res[name] = rec
        stop(p)

    out = os.path.join(TMP, "_bench_generic9b.json")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n" + "#" * 92)
    print("# 汇总（英语 34 / 日语 15，自动判定）")
    print("#" * 92)
    for name, rec in res.items():
        e, j = rec["英语"], rec["日语"]
        print(f"{name:24s} 英语 {e['ok']:2d}/{e['n']} ({e['ok']/e['n']*100:3.0f}%)   "
              f"日语 {j['ok']:2d}/{j['n']} ({j['ok']/j['n']*100:3.0f}%)   "
              f"中位 {e['lat']}/{j['lat']}ms")
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    main()
