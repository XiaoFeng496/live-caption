"""本地 Index-Translate-2B-Q4：多轮 messages 到底「认不认」——用上下文敏感句做定向探针。

bench_local_index_multi.py 只测了「复述率 0/20」，证明的是**不污染**；
本脚本测**是否真的生效**：同一句当前句配两段不同上文，若译文随之改变，说明多轮被模型读进去了。
另外给一组 3 轮历史，看长度增加后是否仍稳定（2B 容易被历史挤掉规则）。

判定口径：不判分、不对答案，只看同一句在不同上文下是否产生不同译文 + 是否复述上文。
"""
import json, os, socket, subprocess, sys, time, urllib.request as ur, difflib

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)

IDX_P = "请将以下文本翻译为简体中文，直接输出翻译结果，不要进行任何解释。\n\n{}"
MODEL = "models/Index-Translate-2B-Q4_K_M.gguf"
op = ur.build_opener(ur.ProxyHandler({}))

with socket.socket() as sk:          # 动态取空闲端口，不动机器上已在跑的服务
    sk.bind(("127.0.0.1", 0))
    PORT = sk.getsockname()[1]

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

    def post(msgs, max_tokens=100):
        body = json.dumps({"messages": msgs, "max_tokens": max_tokens, "temperature": 0.0,
                           "cache_prompt": True,
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        req = ur.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                         headers={"Content-Type": "application/json"})
        t = time.time()
        with op.open(req, timeout=60) as r:
            out = json.loads(r.read().decode())
        return out["choices"][0]["message"]["content"], (time.time() - t) * 1000

    def run(hist, cur):
        """hist = [(src, zh)], cur = 原文；返回 (译文, 复述率, 毫秒)"""
        msgs = []
        for s, z in hist[-2:]:
            msgs.append({"role": "user", "content": IDX_P.format(s)})
            msgs.append({"role": "assistant", "content": z})
        msgs.append({"role": "user", "content": IDX_P.format(cur)})
        zh, ms = post(msgs)
        zh = (zh or "").strip()
        e = max([difflib.SequenceMatcher(None, zh, z).ratio()
                 for _, z in hist[-2:] if z] or [0.0])
        return zh, round(e, 2), round(ms)

    def pair(title, hist_src, cur, rounds=2):
        # 先用同一套形状把上文翻出来（历史译文由模型自己给，和线上一致）
        hist = []
        for s in hist_src[:rounds]:
            z, _, _ = run(hist, s)
            hist.append((s, z))
        zh, e, ms = run(hist, cur)
        return {"hist": hist, "cur": cur, "zh": zh, "echo": e, "ms": ms}

    print("=" * 78)
    print("探针 1：同一句 “He wrote me a script.” 配两段不同上文")
    print("=" * 78)
    A = pair("医疗", ["The doctor said my infection is getting worse."], "He wrote me a script.")
    B = pair("影视", ["We just finished shooting the last scene of the movie."], "He wrote me a script.")
    base, _, ms0 = run([], "He wrote me a script.")
    for tag, r in (("无上文", {"zh": base, "ms": ms0}), ("医疗后", A), ("影视后", B)):
        print(f"  {tag:5s} → {r['zh']}   (echo {r.get('echo','-')}, {r['ms']}ms)")
    print(f"  两段上文译文是否不同：{'是' if A['zh'].strip() != B['zh'].strip() else '否'}")

    print()
    print("=" * 78)
    print("探针 2：同一句 “It's too short.” 配两段不同上文")
    print("=" * 78)
    C = pair("简历", ["I sent my résumé to the recruiter this morning."], "It's too short.")
    D = pair("裙子", ["The dress arrived but the size is wrong."], "It's too short.")
    base2, _, ms0b = run([], "It's too short.")
    for tag, r in (("无上文", {"zh": base2, "ms": ms0b}), ("简历后", C), ("裙子后", D)):
        print(f"  {tag:5s} → {r['zh']}   (echo {r.get('echo','-')}, {r['ms']}ms)")
    print(f"  两段上文译文是否不同：{'是' if C['zh'].strip() != D['zh'].strip() else '否'}")

    print()
    print("=" * 78)
    print("探针 3：3 轮历史 vs 2 轮（看变长后是否仍稳、是否开始复述）")
    print("=" * 78)
    E = pair("三轮", ["The doctor said my infection is getting worse.",
                     "I picked up the pills at the pharmacy.",
                     "Now the rash is spreading."], "He wrote me a script.", rounds=3)
    for i, (s, z) in enumerate(E["hist"], 1):
        print(f"  轮{i}: {s} → {z}")
    print(f"  当前: {E['cur']} → {E['zh']}   (echo {E['echo']}, {E['ms']}ms)")

    print()
    print("=" * 78)
    print("探针 4：线上窗口只有 2 句 —— 医疗上文逐句加到 N=1/2/3，看哪一档才能救 script")
    print("=" * 78)
    MED = ["The doctor said my infection is getting worse.",
           "I picked up the pills at the pharmacy.",
           "Now the rash is spreading."]
    scale = {}
    for n in (1, 2, 3):
        hist = []
        for s in MED:
            z, _, _ = run(hist, s)
            hist.append((s, z))
            if len(hist) == n:
                break
        zh, e, ms = run(hist[-2:], "He wrote me a script.")
        scale[n] = {"zh": zh, "echo": e, "ms": ms, "hist": hist}
        print(f"  N={n}（实际送 {min(n,2)} 句）→ {zh}   (echo {e}, {ms}ms)")

    json.dump({"A": A, "B": B, "base": base, "C": C, "D": D, "base2": base2, "E": E,
               "scale": scale},
              open(os.path.join(HERE, "_tmp", "_bench_local_index_ctx_probe.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
finally:
    proc.terminate()
