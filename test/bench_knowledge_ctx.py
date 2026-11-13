"""用真实教学视频语料（Nico's English Corner / knowledge）测上下文收益。

对照组：同一模型、同一 prompt、同一 max_tokens，只改「是否挂多轮历史」。
语料是 SRT 逐句切分（96 句），碎片句多，正好检验指代能否被上文补全。

用法：
  python test/bench_knowledge_ctx.py --backend 9B
  python test/bench_knowledge_ctx.py --backend local2b
"""
import argparse
import difflib
import importlib.util
import json
import os
import re
import sys
import time

# 语料与 SRT 都在工作区 corpus/，软件目录只留引用
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from corpus_bridge import KNOWLEDGE_SRT  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRT = KNOWLEDGE_SRT
OUT = os.path.join(ROOT, "_tmp")

BACKENDS = {
    "2B": ("Index-Translate-2B", None),
    "9B": ("Index-Translate-9B", None),
    "35B": ("Index-Translate-35B-A3B", None),
    "local2b": ("models/Index-Translate-2B-Q4_K_M.gguf", "E:/llama/llama-server.exe"),
    "local9b": ("models/Index-Translate-9B-Q3_K_M.gguf", "E:/llama/llama-server.exe"),
}

MAXTOK = 160


def load_lc():
    sp = importlib.util.spec_from_file_location("lc", os.path.join(ROOT, "live_caption.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def parse_srt(path):
    raw = open(path, encoding="utf-8-sig").read()
    out = []
    for b in re.split(r"\r?\n\r?\n", raw.strip()):
        L = [x for x in b.splitlines() if x.strip()]
        if len(L) >= 3 and L[0].strip().isdigit():
            out.append(" ".join(L[2:]).strip())
    return out


def make(lc, backend, ctx):
    model, exe = BACKENDS[backend]
    common = dict(use_context=ctx, style="index", max_tokens=MAXTOK, timeout=60.0)
    if exe:
        tr = lc.Translator(exe, model, 8802, 2048, **common)
        # 产品里本地 index 默认 multiturn=False（2B 收益不稳）；这里做对照实验，强制跟随 ctx
        tr.multiturn = ctx
        return tr
    return lc.Translator(None, "", remote={"url": "https://index-translate.bilibili.com",
                                          "model": model}, **common)


def run_one(lc, backend, ctx, sents):
    tr = make(lc, backend, ctx)
    tr.warmup()          # 预热后 prev/hist 会被清空，正式计时从第 1 句开始
    rows = []
    for i, s in enumerate(sents, 1):
        t0 = time.time()
        err = ""
        try:
            zh = tr.translate(s)
        except Exception as e:
            zh, err = "", repr(e)
        ms = (time.time() - t0) * 1000
        rows.append({"i": i, "src": s, "zh": zh, "ms": round(ms), "err": err})
        if i % 20 == 0:
            print(f"  {backend} ctx={ctx} {i}/{len(sents)}", flush=True)
    if tr.proc is not None:
        tr.close()
    return rows


def stats(rows):
    empty = sum(1 for r in rows if not r["zh"])
    # 复述：与前面任意一条输出高度相似（说明在抄上文而不是翻当前句）
    echo = 0
    seen = []
    for r in rows:
        if r["zh"]:
            best = max((difflib.SequenceMatcher(None, r["zh"], z).ratio() for z in seen[-3:]), default=0)
            if best > 0.55 and len(r["zh"]) > 8:
                echo += 1
            seen.append(r["zh"])
    lat = sorted(r["ms"] for r in rows)
    return {
        "n": len(rows),
        "empty": empty,
        "echo": echo,
        "ms_med": lat[len(lat) // 2] if lat else 0,
        "ms_p90": lat[int(len(lat) * 0.9)] if lat else 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="9B", choices=list(BACKENDS))
    ap.add_argument("--srt", default=SRT)
    a = ap.parse_args()

    sents = parse_srt(a.srt)
    print(f"语料 {len(sents)} 句", flush=True)
    lc = load_lc()

    res = {}
    for ctx in (False, True):
        key = "多轮" if ctx else "无ctx"
        print(f"\n== {a.backend} / {key} ==", flush=True)
        rows = run_one(lc, a.backend, ctx, sents)
        res[key] = {"rows": rows, **stats(rows)}
        print(f"  {key}: {res[key]}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"_bench_knowledge_{a.backend}.json")
    json.dump(res, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 逐句对照表，供人工复核
    t = os.path.join(OUT, f"_bench_knowledge_{a.backend}.txt")
    with open(t, "w", encoding="utf-8") as f:
        for i, s in enumerate(sents):
            f.write(f"[{i+1:3d}] {s}\n")
            f.write(f"   无: {res['无ctx']['rows'][i]['zh']}\n")
            f.write(f"   多: {res['多轮']['rows'][i]['zh']}\n\n")
    print("\n写出：", p)
    print("对照：", t)


if __name__ == "__main__":
    main()
