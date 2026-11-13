"""短视频语料（8 句，来自工作区 corpus/短视频翻译测试.txt）上，多轮 messages 到底有没有提升。

对比四组：
  本地 Index-2B-Q4   无上下文 / 多轮 messages（脚本内临时把 multiturn 打开，模拟「如果本地也走多轮」）
  在线 Index-9B      无上下文 / 多轮 messages
  Hy-MT2-1.8B (v3)   无上下文 / system 挂最近两句译文（现役基线，机制不是多轮）

输出: _tmp/_bench_short_video_ctx.json
"""
import importlib.util, json, os, statistics, sys, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(HERE, "_tmp")

# 语料单一来源：工作区 corpus/translation_corpus.py
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from corpus_bridge import USER20, NOTE, SHORT  # noqa: E402

_s2 = importlib.util.spec_from_file_location("lc", os.path.join(HERE, "live_caption.py"))
lc = importlib.util.module_from_spec(_s2)
_s2.loader.exec_module(lc)

SRV = "E:/llama/llama-server.exe"
API = {"url": "https://index-translate.bilibili.com", "model": "Index-Translate-9B"}


def build(kind, ctx):
    if kind == "local2b":
        tr = lc.Translator(SRV, "models/Index-Translate-2B-Q4_K_M.gguf", 8811, 2048,
                           use_context=ctx, style="index")
        tr.multiturn = ctx          # 当前实现里本地 index 固定单条 user，这里手动打开以做对比
        return tr
    if kind == "hy":
        return lc.Translator(SRV, "models/Hy-MT2-1.8B-Q4_K_M.gguf", 8812, 2048,
                             use_context=ctx, style="v3")
    if kind == "api9b":
        return lc.Translator(None, "", use_context=ctx, style="index", remote=API)
    raise ValueError(kind)


GROUPS = [("本地2B", "local2b"), ("在线9B", "api9b"), ("Hy1.8B", "hy")]


def run(kind, ctx):
    tr = build(kind, ctx)
    rows = []
    for cid, src, note in SHORT:
        t = time.time()
        try:
            zh = tr.translate(src)
            err = None
        except Exception as e:
            zh, err = "", repr(e)
        rows.append({"tag": cid, "src": src, "zh": zh, "ms": round((time.time() - t) * 1000),
                     "err": err})
        print(f"  [{cid}] {zh or '(空)'}", flush=True)
    tr.close()
    return {"rows": rows, "lat": round(statistics.median(r["ms"] for r in rows))}


def main():
    out = {}
    for label, kind in GROUPS:
        for ctx in (False, True):
            key = f"{label}_{'ctx' if ctx else 'noctx'}"
            print(f"\n=== {label}  {'多轮/带上下文' if ctx else '无上下文'} ===", flush=True)
            out[key] = run(kind, ctx)
            print(f"  延迟中位 {out[key]['lat']}ms", flush=True)

    with open(os.path.join(TMP, "_bench_short_video_ctx.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print("\n\n" + "=" * 100)
    print("逐句对照（8 句短视频语料）")
    print("=" * 100)
    cols = [f"{lb}_{'ctx' if c else 'noctx'}" for lb, _ in GROUPS for c in (False, True)]
    for i, (cid, src, note) in enumerate(SHORT):
        print(f"\n[{cid}] {src}")
        print(f"      考点：{note}")
        for c in cols:
            r = out[c]["rows"][i]
            print(f"  {c:12s} {r['zh'] or '(空)'}")
    print("\n延迟中位：", "  ".join(f"{k}={v['lat']}ms" for k, v in out.items()))
    print("明细已写入 _tmp/_bench_short_video_ctx.json")


if __name__ == "__main__":
    main()
