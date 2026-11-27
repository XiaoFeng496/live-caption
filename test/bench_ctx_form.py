# -*- coding: utf-8 -*-
"""Hy-MT3-1.8B 上下文形态横评 + 模板3 能否纠正 tpl7 的书面化。

上一轮发现 tpl7（模板7 背景）英语 33/34 最高，但译文整体变书面（补句号、口语随性度下降）。
本轮只变「上下文怎么进」和「风格怎么约束」：

  base      无上下文
  ctxsys    现状：system 尾巴挂最近两句译文
  tpl7      模板7：user 【背景信息】= 原文+译文
  tpl7zh    模板7：user 【背景信息】= 只挂译文
  tpl7asr   模板7 + 把「以下文本」改成「以下语音转写文本」（验证书面化是否来自这个词）
  tpl7s     模板7 + system 追加模板3 的风格句（回答 Q1）
  multi     多轮 messages：user=上句(套模板) / assistant=上句译文

日语组也让上下文进入（上一轮已证明 MT3 不退化），组内独立累积，天然同语种。
风格用代理指标量化：句号率、平均字数、书面词、口语词。
用法: .venv/Scripts/python.exe test/bench_ctx_form.py
"""
import importlib.util, os, sys, json, time, subprocess, statistics

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(HERE, "_tmp")

_s = importlib.util.spec_from_file_location("bp", os.path.join(HERE, "test", "bench_prompt_struct.py"))
bp = importlib.util.module_from_spec(_s)
_s.loader.exec_module(bp)
lc, EN, JA, USER20, judge = bp.lc, bp.EN, bp.JA, bp.USER20, bp.judge
USER_CASES = bp.USER_CASES

TARGET = "简体中文"
STYLE_RULE = ("\n\n翻译风格要严格符合【口语化、贴近屏幕字幕，像中文母语者平时说话，不要翻译腔，"
              "不要书面语】")

BOOK_WORDS = ["因此", "然而", "非常", "确实", "进行", "予以", "并且", "以及", "此外", "从而", "较为"]
SPOKEN_WORDS = ["呗", "啊", "呀", "嘛", "咋", "挺", "就", "呢", "吧", "哦", "欸"]


def bg_full(hist):
    return "\n".join("原文：%s\n译文：%s" % (s, z) for s, z in hist)


def bg_zh(hist):
    return "\n".join("上文译文：「%s」" % z for _, z in hist)


def build(variant, src, hist):
    sysp = bp.sys_for(src)
    if variant == "base":
        return [{"role": "system", "content": sysp},
                {"role": "user", "content": bp.TR_WRAP.format(src)}]
    if variant == "ctxsys":
        return [{"role": "system", "content": sysp + (bp.sys_ctx(hist) if hist else "")},
                {"role": "user", "content": bp.TR_WRAP.format(src)}]
    if variant == "multi":
        msgs = [{"role": "system", "content": sysp}]
        for s, z in hist:
            msgs.append({"role": "user", "content": bp.TR_WRAP.format(s)})
            msgs.append({"role": "assistant", "content": z})
        msgs.append({"role": "user", "content": bp.TR_WRAP.format(src)})
        return msgs

    if variant == "tpl7zh":
        bg = bg_zh(hist)
        head = ("【背景信息】\n%s\n请结合背景信息将以下文本翻译为%s。\n" % (bg, TARGET)) if bg \
            else ("请将以下文本翻译为%s。\n" % TARGET)
    elif variant == "tpl7asr":
        bg = bg_full(hist)
        head = ("【背景信息】\n%s\n请结合背景信息，将以下语音转写文本翻译为%s，只输出译文。\n" % (bg, TARGET)) if bg \
            else ("请将以下语音转写文本翻译为%s，只输出译文。\n" % TARGET)
    else:  # tpl7 / tpl7s
        bg = bg_full(hist)
        head = ("【背景信息】\n%s\n请结合背景信息将以下文本翻译为%s。\n" % (bg, TARGET)) if bg \
            else ("请将以下文本翻译为%s。\n" % TARGET)

    if variant == "tpl7s":
        sysp += STYLE_RULE
    return [{"role": "system", "content": sysp},
            {"role": "user", "content": head + "【待翻译文本】\n" + src}]


def style_metrics(rows):
    text = "".join(r["zh"] for r in rows if r["zh"])
    n = max(1, len(text))
    nrows = max(1, sum(1 for r in rows if r["zh"]))
    return {
        "句号率": text.count("。") / nrows,                       # 每条平均句号数
        "平均字数": n / nrows,
        "书面词": sum(text.count(w) for w in BOOK_WORDS),
        "口语词": sum(text.count(w) for w in SPOKEN_WORDS),
    }


def run_group(variant, cases):
    hist, rows, lat = [], [], []
    for src, tag, want, forbid in cases:
        msgs = build(variant, src, hist)
        raw, ms, ct = bp.post(msgs)
        zh = lc._clean_tr(raw)
        if lc._untranslated(zh, src):
            zh = ""
        lat.append(ms)
        rows.append({"src": src, "tag": tag, "zh": zh, "j": judge(zh, want, forbid)})
        if zh:
            hist = (hist + [(src, zh)])[-2:]
    return {"rows": rows, "lat": round(statistics.median(lat)),
            "ok": sum(1 for r in rows if r["j"] == "OK"),
            "n": sum(1 for r in rows if r["j"] != "?"),
            "bad": sum(1 for r in rows if r["j"] == "BAD"),
            "miss": sum(1 for r in rows if r["j"] == "MISS")}


def main():
    proc = subprocess.Popen(
        [bp.SRV, "-m", bp.MODEL, "-ngl", "99", "--port", str(bp.PORT), "-c", "8192",
         "--no-webui", "--log-disable", "-np", "1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        if not bp.wait():
            print("server 没起来")
            return
        bp.post([{"role": "user", "content": "你好"}], 16)
        variants = ["base", "ctxsys", "tpl7", "tpl7zh", "tpl7asr", "tpl7s", "multi"]
        res = {}
        for v in variants:
            t0 = time.time()
            res[v] = {g: run_group(v, c) for g, c in
                      (("英语", EN), ("日语", JA), ("用户", USER_CASES))}
            e, j, u = res[v]["英语"], res[v]["日语"], res[v]["用户"]
            m = style_metrics(u["rows"])
            print(f"{v:8s} 英语 {e['ok']:2d}/{e['n']}  日语 {j['ok']:2d}/{j['n']}  "
                  f"错译 {e['bad']+j['bad']}  漏译 {e['miss']+j['miss']}  "
                  f"延迟 {e['lat']}/{j['lat']}ms | 用户素材: 句号/条 {m['句号率']:.2f}  "
                  f"{m['平均字数']:.1f}字  书面{m['书面词']} 口语{m['口语词']}  ({time.time()-t0:.0f}s)",
                  flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

    json.dump(res, open(os.path.join(TMP, "_bench_ctx_form.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n" + "#" * 104)
    print("# 汇总")
    print("#" * 104)
    print(f"{'变体':9s} {'英语':>9s} {'日语':>9s} {'错译':>5s} {'漏译':>5s} {'延迟':>9s} "
          f"{'句号/条':>8s} {'字/条':>6s} {'书面词':>6s} {'口语词':>6s}")
    for v in variants:
        e, j, u = res[v]["英语"], res[v]["日语"], res[v]["用户"]
        m = style_metrics(u["rows"])
        print(f"{v:9s} {e['ok']:2d}/{e['n']:<2d} ({e['ok']/e['n']*100:3.0f}%) "
              f"{j['ok']:2d}/{j['n']:<2d} ({j['ok']/j['n']*100:3.0f}%) "
              f"{e['bad']+j['bad']:5d} {e['miss']+j['miss']:5d} "
              f"{e['lat']:4d}/{j['lat']:<4d}ms {m['句号率']:8.2f} {m['平均字数']:6.1f} "
              f"{m['书面词']:6d} {m['口语词']:6d}")

    print("\n" + "#" * 104)
    print("# 用户素材 20：base / tpl7 / tpl7asr / tpl7s 并排（看书面化到底在不在）")
    print("#" * 104)
    for a, b, c, d in zip(res["base"]["用户"]["rows"], res["tpl7"]["用户"]["rows"],
                          res["tpl7asr"]["用户"]["rows"], res["tpl7s"]["用户"]["rows"]):
        if a["zh"] == b["zh"] == c["zh"] == d["zh"]:
            continue
        print(f"  [{a['tag']:4s}] {a['src'][:56]}")
        print(f"     base    {a['zh']}")
        print(f"     tpl7    {b['zh']}")
        print(f"     tpl7asr {c['zh']}")
        print(f"     tpl7s   {d['zh']}")

    print("\n" + "#" * 104)
    print("# 上下文形态：英语 34 逐句变化（与 base 比，只列判定变化的）")
    print("#" * 104)
    for v in ("ctxsys", "tpl7", "tpl7asr", "multi"):
        print(f"\n--- {v} ---")
        ch = [(a, b) for a, b in zip(res["base"]["英语"]["rows"], res[v]["英语"]["rows"])
              if a["j"] != b["j"]]
        if not ch:
            print("  判定无变化")
        for a, b in ch:
            print(f"  {a['tag']}/{a['src'][:44]}")
            print(f"     base({a['j']}) {a['zh']}")
            print(f"     {v:6s}({b['j']}) {b['zh']}")

    print("\n结果已写入", os.path.join(TMP, "_bench_ctx_form.json"))


if __name__ == "__main__":
    main()
