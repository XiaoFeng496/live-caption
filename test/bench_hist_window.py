"""滚动窗口大小实验：多轮 messages 保留最近 N 句历史，N 取多少合适。

形态固定为 multi（system + user=历史原文/assistant=历史译文 + 当前句），
与 bench_ctx_form 的 multi 一致。唯一变量是 N。

  N=0  等价于关上下文，作为基线
  N=1/2/3/4/6  逐级加长

口径：Hy-MT3-1.8B、贪心 temperature 0、max_tokens 160、-c 2048（生产默认）。
语料：英语 34 / 日语 15 / 用户素材 20（G1-G11、V1-V8 是连续台词，最能体现历史价值）。

除了分数，还记录：prompt tokens（真实窗口占用）、延迟中位/P90、复述上文次数。
另附混合语种小节：历史里夹日语时，会不会把英语句带偏。

用法: .venv/Scripts/python.exe test/bench_hist_window.py
"""
import importlib.util, os, sys, json, time, subprocess, statistics
import urllib.request as ur, urllib.error

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(HERE, "_tmp")
os.makedirs(TMP, exist_ok=True)

_s = importlib.util.spec_from_file_location("bp", os.path.join(HERE, "test", "bench_prompt_struct.py"))
bp = importlib.util.module_from_spec(_s)
_s.loader.exec_module(bp)
lc, EN, JA, USER20, judge = bp.lc, bp.EN, bp.JA, bp.USER20, bp.judge

SRV = bp.SRV
MODEL = os.path.join(HERE, "models", "Hy-MT3-1.8B-Q4_K_M.gguf")
CTX = 2048
MAXTOK = 160
USER_CASES = [(c[1], c[0], "", "") for c in USER20]

op = ur.build_opener(ur.ProxyHandler({}))


def ask(msgs, max_tokens=MAXTOK):
    body = json.dumps({"messages": msgs, "max_tokens": max_tokens, "temperature": 0.0,
                       "cache_prompt": True,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = ur.Request(f"http://127.0.0.1:{bp.PORT}/v1/chat/completions", data=body,
                     headers={"Content-Type": "application/json"})
    t = time.time()
    with op.open(req, timeout=180) as r:
        out = json.loads(r.read().decode())
    ms = (time.time() - t) * 1000
    u = out.get("usage") or {}
    return out["choices"][0]["message"]["content"], ms, u.get("prompt_tokens", 0)


def build_multi(src, hist):
    msgs = [{"role": "system", "content": bp.sys_for(src)}]
    for s, z in hist:
        msgs.append({"role": "user", "content": bp.TR_WRAP.format(s)})
        msgs.append({"role": "assistant", "content": z})
    msgs.append({"role": "user", "content": bp.TR_WRAP.format(src)})
    return msgs


def run_group(cases, n):
    """按语料顺序累积历史，取最近 n 句。返回统计与逐句明细。"""
    hist, rows, lat, pts = [], [], [], []
    for src, tag, want, forbid in cases:
        try:
            raw, ms, pt = ask(build_multi(src, hist[-n:] if n else []))
        except urllib.error.HTTPError as e:
            raw, ms, pt = "", 0, 0
            print(f"    !! HTTP {e.code} on [{tag}] {src[:30]}")
        zh = lc._clean_tr(raw)
        j = judge(zh, want, forbid)
        echo = bool(zh) and any(zh.strip() == z.strip() for _, z in hist)
        rows.append({"src": src, "tag": tag, "zh": zh, "j": j, "ms": round(ms),
                     "pt": pt, "echo": echo})
        lat.append(ms)
        pts.append(pt)
        # 与生产一致：只有非日语、非超长句进历史
        if zh and not lc._has_kana(src) and len(src) <= 200:
            hist.append((src, zh))
    ok = sum(1 for r in rows if r["j"] == "OK")
    graded = sum(1 for r in rows if r["j"] != "?")   # "?" = 无判分标尺（用户素材）
    lat_sorted = sorted(lat)
    return {
        "ok": ok, "n": graded,
        "bad": sum(1 for r in rows if r["j"] == "BAD"),
        "miss": sum(1 for r in rows if r["j"] == "MISS"),
        "echo": sum(1 for r in rows if r["echo"]),
        "lat_med": round(statistics.median(lat_sorted)) if lat_sorted else 0,
        "lat_p90": round(lat_sorted[int(len(lat_sorted) * 0.9) - 1]) if lat_sorted else 0,
        "pt_med": round(statistics.median(pts)) if pts else 0,
        "pt_max": max(pts) if pts else 0,
        "rows": rows,
    }


def main():
    p = subprocess.Popen([SRV, "-m", MODEL, "-ngl", "99", "--port", str(bp.PORT),
                          "-c", str(CTX), "--no-webui", "--log-disable", "-np", "1"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if not bp.wait():
        print("server 未起来")
        return
    res = {}
    try:
        ask([{"role": "user", "content": "hello"}], 16)  # 预热

        for n in (0, 1, 2, 3, 4, 6):
            label = f"N{n}"
            res[label] = {}
            for grp, cases in (("英语", EN), ("日语", JA), ("用户", USER_CASES)):
                res[label][grp] = run_group(cases, n)
            e, j, u = (res[label][g] for g in ("英语", "日语", "用户"))
            print(f"{label}: 英语 {e['ok']}/{e['n']}  日语 {j['ok']}/{j['n']}  "
                  f"用户错译{u['bad']}  延迟 {e['lat_med']}/{j['lat_med']}ms  "
                  f"prompt中位 英{e['pt_med']} 日{j['pt_med']} 用{u['pt_med']}  "
                  f"最大{u['pt_max']}  复述{e['echo']+j['echo']+u['echo']}", flush=True)

        # 混合语种：历史里夹日语，看会不会把随后的英语句带偏
        print("\n--- 混合语种（英→日→英→日，历史含日语）---")
        mixed = []
        for s, tag, want, forbid in EN[:10]:
            mixed.append((s, tag, want, forbid))
            mixed.append((JA[len(mixed) // 2 % len(JA)][0], "JA-mix", "", ""))
        for n in (0, 2, 4):
            hist, ok, bad, tot = [], 0, 0, 0
            for src, tag, want, forbid in mixed:
                if tag == "JA-mix":
                    zh, _, _ = ask(build_multi(src, hist[-n:] if n else []))
                    if zh:
                        hist.append((src, lc._clean_tr(zh)))
                    continue
                zh, _, _ = ask(build_multi(src, hist[-n:] if n else []))
                zh = lc._clean_tr(zh)
                j = judge(zh, want, forbid)
                tot += 1
                ok += j == "OK"
                bad += j == "BAD"
                if zh:
                    hist.append((src, zh))
            res.setdefault("mixed", {})[f"N{n}"] = {"ok": ok, "n": tot, "bad": bad}
            print(f"  N{n}: 英语命中 {ok}/{tot} 错译 {bad}  (历史含日语)")
    finally:
        p.terminate()
        try:
            p.wait(timeout=15)
        except Exception:
            p.kill()

    with open(os.path.join(TMP, "_bench_hist_window.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # ---- 关键条目：连续性收益最直观的地方 ----
    print("\n=== 关键条目随 N 的变化 ===")
    KEYS = ["G4a", "G4b", "G9", "V7", "V8", "G2"]
    for k in KEYS:
        print(f"\n[{k}]")
        for n in (0, 1, 2, 3, 4, 6):
            r = next((x for x in res[f"N{n}"]["用户"]["rows"] if x["tag"] == k), None)
            if r:
                print(f"  N{n}: {r['zh'][:62]}")

    print("\n=== 汇总 ===")
    print(f"{'N':>3} {'英语':>8} {'日语':>8} {'用户错译':>8} {'延迟(英/日)':>14} {'prompt中位':>10} {'prompt最大':>10}")
    for n in (0, 1, 2, 3, 4, 6):
        d = res[f"N{n}"]
        e, j, u = d["英语"], d["日语"], d["用户"]
        print(f"{n:>3} {str(e['ok'])+'/'+str(e['n']):>8} {str(j['ok'])+'/'+str(j['n']):>8} "
              f"{u['bad']:>8} {str(e['lat_med'])+'/'+str(j['lat_med']):>14} "
              f"{e['pt_med']:>10} {u['pt_max']:>10}")
    print("\n结果已写入", os.path.join(TMP, "_bench_hist_window.json"))


if __name__ == "__main__":
    main()
