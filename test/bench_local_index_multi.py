"""验证：本地 llama.cpp + Index-Translate-2B-Q4 用多轮 messages 带上下文，会不会复述上文。

bench_index3.py 已证明 API 三档（含 2B）多轮 0 复述；本地 2B 只测过「拼 prompt」（11/20 复述）。
本脚本补上本地多轮这一格，判定口径与 bench_index3.echo_rate 一致（difflib > 0.55）。
"""
import importlib.util, json, os, subprocess, sys, time, urllib.request as ur

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)

_s = importlib.util.spec_from_file_location("bi", os.path.join(HERE, "test", "bench_index.py"))
bi = importlib.util.module_from_spec(_s)
_s.loader.exec_module(bi)
USER20, IDX_P, _clean_tr, _untranslated = bi.USER20, bi.IDX_P, bi._clean_tr, bi._untranslated

PORT = 8811
MODEL = "models/Index-Translate-2B-Q4_K_M.gguf"
op = ur.build_opener(ur.ProxyHandler({}))

proc = subprocess.Popen(["E:/llama/llama-server.exe", "-m", MODEL, "-ngl", "99",
                         "--port", str(PORT), "-c", "2048", "--no-webui", "--log-disable",
                         "-np", "1"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
try:
    t0 = time.time()
    while time.time() - t0 < 120:
        try:
            with op.open(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.3)
    else:
        raise SystemExit("server 没起来")

    def post(msgs):
        body = json.dumps({"messages": msgs, "max_tokens": 100, "temperature": 0.0,
                           "cache_prompt": True,
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        req = ur.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                         headers={"Content-Type": "application/json"})
        with op.open(req, timeout=60) as r:
            return json.loads(r.read().decode())["choices"][0]["message"]["content"]

    import difflib
    hist, rows, echoed = [], [], 0
    for cid, src in USER20:
        msgs = []
        for s, z in hist[-2:]:
            msgs.append({"role": "user", "content": IDX_P.format(s)})
            msgs.append({"role": "assistant", "content": z})
        msgs.append({"role": "user", "content": IDX_P.format(src)})
        zh = _clean_tr(post(msgs))
        e = 0.0
        for _, hz in hist[-2:]:
            if hz:
                e = max(e, difflib.SequenceMatcher(None, zh, hz).ratio())
        if e > 0.55:
            echoed += 1
        rows.append({"tag": cid, "src": src, "zh": zh, "echo": round(e, 2)})
        print(f"[{cid:4s}] {e:.2f} {zh[:64] if zh else '(空)'}", flush=True)
        if zh and not _untranslated(zh, src):
            hist.append((src, zh))

    print(f"\n本地 Index-2B-Q4 多轮：复述 {echoed}/20")
    json.dump(rows, open(os.path.join(HERE, "_tmp", "_bench_local_index_multi.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=1)
finally:
    proc.terminate()
