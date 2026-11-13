"""用真实素材的 20 句（工作区 corpus/ 下两份 txt），对照测 3 个模型。

每句都按实机配置跑两组：
  无上下文 —— 单句隔离，看模型本身的语感
  有上下文 —— 连续句流，hist 自动累积（Hy 挂 system 最近两句译文，Qwen 走多轮）
Hy-MT2 用 style=v3（日英分流，英语带上下文），Qwen3.5 用 style=qwen。
用法: python bench_user20.py
"""
import importlib.util, os, sys, json, time, subprocess, urllib.request as ur, statistics

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(HERE, "_tmp")
os.makedirs(TMP, exist_ok=True)
SRV = os.path.join(HERE, "llama", "llama-server.exe")
MODELS_DIR = os.path.join(HERE, "models")

_spec = importlib.util.spec_from_file_location("lc", os.path.join(HERE, "live_caption.py"))
lc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lc)

MODELS = [
    ("Hy-MT2-1.8B", "Hy-MT2-1.8B-Q4_K_M.gguf", "v3"),
    ("Qwen3.5-2B", "Qwen3.5-2B-Q4_K_M.gguf", "qwen"),
    ("Qwen3.5-4B", "Qwen3.5-4B-Q4_K_M.gguf", "qwen"),
]

# (id, 原文, 官方参考译文(空=无), 判分要点)
# 语料单一来源：工作区 corpus/translation_corpus.py（本目录不再内嵌副本）
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from corpus_bridge import USER_CASES  # noqa: E402
CASES = USER_CASES



def kill_all():
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"],
                   capture_output=True, text=True)
    time.sleep(1.5)


def run_model(name, fn, style):
    path = os.path.join(MODELS_DIR, fn)
    if not os.path.exists(path):
        print(f"跳过 {name}（缺文件）")
        return None
    print("=" * 96)
    print(f"### {name}  style={style}")
    print("=" * 96, flush=True)
    t0 = time.time()
    tr = lc.Translator(SRV, path, port=8802, ctx=2048, use_context=False,
                       timeout=90.0, max_tokens=160, style=style)
    load_s = time.time() - t0
    tr.warmup()
    rec = {"style": style, "load_s": round(load_s, 1), "off": {}, "on": {}, "lat": {}}

    def batch(tag):
        out, lat = {}, []
        for cid, src, ref, note in CASES:
            try:
                t1 = time.time()
                zh = tr.translate(src)
                ms = (time.time() - t1) * 1000
                out[cid] = zh
                if zh:
                    lat.append(ms)
            except Exception as e:
                out[cid] = f"<异常 {type(e).__name__}>"
            print(f"  [{cid}] {out[cid] or '(空)'}", flush=True)
        rec["lat"][tag] = round(statistics.median(lat), 0) if lat else 0
        return out

    print(f"\n-- 无上下文 --", flush=True)
    rec["off"] = batch("off")
    # 切到实机配置：开上下文，清干净历史
    tr.use_context = True
    tr.multiturn = style == "qwen"
    tr.use_sys_ctx = style in ("v1", "v2", "v3")
    tr.warmup()
    print(f"\n-- 有上下文（实机配置）--", flush=True)
    rec["on"] = batch("on")
    tr.close()
    kill_all()
    return rec


def main():
    kill_all()
    results = {}
    for name, fn, style in MODELS:
        r = run_model(name, fn, style)
        if r:
            results[name] = r

    with open(os.path.join(TMP, "_bench_user20.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    names = list(results)
    for tag, label in (("off", "无上下文"), ("on", "有上下文")):
        print("\n\n" + "#" * 96)
        print(f"# 按句对照 —— {label}")
        print("#" * 96)
        for cid, src, ref, note in CASES:
            print(f"\n── {cid} ── {src}")
            if ref:
                print(f"   官方 : {ref}")
            print(f"   要点 : {note}")
            for n in names:
                print(f"   {n[-3:]:>4s} : {results[n][tag].get(cid) or '(空)'}")
    print("\n结果已写入 _bench_user20.json")


if __name__ == "__main__":
    main()
