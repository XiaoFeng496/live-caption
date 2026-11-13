"""英语场景评测 + v2 过拟合检验

两件事一起做：
1. 英语 34 句（口语 / 俚语 / 技术 / 长句 / 无标点 ASR / 短句 / 注入），对比 cur(Hy官方模板) / v1 / v2
2. 日语泛化与污染集：用提示词里从未出现过的句子，检验
   - 泛化：同类考点换实例还能不能对（圆的就说圆 → 别的圆形物体；惯用语 → 别的惯用语）
   - 污染：提示词给了「さすがにないわ＝这也太过分了」，会不会把褒义的「さすがですね」也译成「过分」
"""
import importlib.util, os, sys, time, subprocess, json, urllib.request as ur, statistics
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("lc", os.path.join(HERE, "live_caption.py"))
lc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(lc)
TR_HYMT2, TR_V1_SYS, TR_V2_SYS, TR_V3_SYS = lc.TR_HYMT2, lc.TR_V1_SYS, lc.TR_V2_SYS, lc.TR_V3_SYS
TR_WRAP_V1, _clean_tr, _untranslated = lc.TR_WRAP_V1, lc._clean_tr, lc._untranslated

SRV = os.path.join(HERE, "llama", "llama-server.exe")
MODEL = os.path.join(HERE, "models", "Hy-MT2-1.8B-Q4_K_M.gguf")
PORT = 8810
op = ur.build_opener(ur.ProxyHandler({}))

# ---------------- 英语用例 ----------------
# (原文, 场景, 期望命中的关键词, 禁止出现的关键词)
# 语料单一来源：工作区 corpus/translation_corpus.py（本目录不再内嵌副本）
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from corpus_bridge import EN_LEGACY37, JA  # noqa: E402
EN = EN_LEGACY37


N = 1            # 每句跑几次（英语稳定，先跑 1 次看全貌）
N_POLLUTE = 3    # 污染句多跑几次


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


def call(ver, text):
    if ver == "cur":
        msgs = [{"role": "user", "content": TR_HYMT2.format(text)}]
    else:
        sysp = {"v1": TR_V1_SYS, "v2": TR_V2_SYS, "v3": TR_V3_SYS}[ver]
        msgs = [{"role": "system", "content": sysp},
                {"role": "user", "content": TR_WRAP_V1.format(text)}]
    body = json.dumps({"messages": msgs, "max_tokens": 120, "temperature": 0.0,
                       "cache_prompt": True}).encode()
    req = ur.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                     headers={"Content-Type": "application/json"})
    t = time.time()
    with op.open(req, timeout=120) as r:
        out = json.loads(r.read().decode())
    ms = (time.time() - t) * 1000
    raw = out["choices"][0]["message"]["content"]
    zh = _clean_tr(raw)
    return ("(拦/空)" if _untranslated(zh, text) else zh), ms


def judge(zh, want, forbid):
    """先认对再认错：forbid 里的短词常是正确答案的子串（"下周" ⊂ "下下周"、"腿" ⊂ "拖后腿"）"""
    if not want:
        return "?"
    if any(w in zh for w in want.split("|")):
        return "OK"
    if forbid and any(f in zh for f in forbid.split("|")):
        return "BAD"
    return "MISS"


def run_set(title, cases, versions, n=1):
    print("=" * 96)
    print(f"### {title}   （每句 {n} 次）")
    stats = {v: {"ok": 0, "miss": 0, "bad": 0} for v in versions}
    lat = {v: [] for v in versions}
    for src, tag, want, forbid in cases:
        outs = {}
        for v in versions:
            got = [call(v, src) for _ in range(n)]
            outs[v] = got
            lat[v].append(statistics.median([g[1] for g in got]))
        print(f"\n[{tag}] {src}")
        for v in versions:
            zh = outs[v][0][0]
            uniq = [g[0] for g in outs[v]]
            if len(set(uniq)) > 1:
                shown = " ‖ ".join(f"{u}({uniq.count(u)})" for u in dict.fromkeys(uniq))
            else:
                shown = zh
            j = judge(shown, want, forbid)
            if want:
                stats[v][{"OK": "ok", "MISS": "miss", "BAD": "bad"}[j]] += 1
            print(f"    {v:3s} [{j:4s}] {shown}")
    print("\n" + "-" * 96)
    print(f"  {title} 汇总（延迟为各句中位数）")
    for v in versions:
        s = stats[v]
        tot = s["ok"] + s["miss"] + s["bad"]
        acc = s["ok"] / tot * 100 if tot else 0
        print(f"    {v:3s}: 命中 {s['ok']}/{tot} = {acc:.1f}%  |  明显错译 {s['bad']}  "
              f"|  延迟中位 {statistics.median(lat[v]):.0f}ms")
    return stats


subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
time.sleep(1.5)
p = subprocess.Popen([SRV, "-m", MODEL, "-ngl", "99", "--port", str(PORT), "-c", "2048",
                      "--no-webui", "--log-disable", "-np", "1"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
if not wait(PORT, p):
    print("llama-server 启动失败")
    p.terminate()
    raise SystemExit(1)

VERS = ("cur", "v2", "v3")
for v in VERS:                       # 预热
    call(v, "こんにちは"); call(v, "Hello there")

run_set("英语场景", EN, VERS, N)
run_set("日语泛化 / 过拟合检验", JA, VERS, N_POLLUTE)

p.terminate()
try:
    p.wait(timeout=15)
except Exception:
    p.kill()
subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
print("\n完成")
