# -*- coding: utf-8 -*-
"""软件目录 -> 工作区语料模块的引用层。本文件不含任何语料数据。

按以下顺序查找语料目录（需含 translation_corpus.py），仓库里不写死任何本机路径：
  1. 环境变量 LIVE_CAPTION_CORPUS
  2. 本仓库内 / 仓库同级的 corpus/
  3. ~/WorkBuddy/*/corpus/（工作区，多个时取目录名最大的）
都不存在时抛错并提示设置环境变量。
"""
import glob
import os
import sys


def _find_corpus_dir():
    env = os.environ.get("LIVE_CAPTION_CORPUS")
    if env:
        return env
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(here, "corpus"),
        os.path.join(os.path.dirname(here), "corpus"),
    ]
    candidates += sorted(
        glob.glob(os.path.join(os.path.expanduser("~"), "WorkBuddy", "*", "corpus")),
        reverse=True,
    )
    for d in candidates:
        if os.path.isfile(os.path.join(d, "translation_corpus.py")):
            return d
    return None


CORPUS_DIR = _find_corpus_dir()
if not CORPUS_DIR or not os.path.isfile(
        os.path.join(CORPUS_DIR, "translation_corpus.py")):
    raise RuntimeError(
        "找不到语料目录（需含 translation_corpus.py）。"
        "请把语料放到仓库同级 corpus/，或设置环境变量 LIVE_CAPTION_CORPUS 指向它。")
if CORPUS_DIR not in sys.path:
    sys.path.insert(0, CORPUS_DIR)
import translation_corpus as _c

CORPUS_PY = _c.__file__
EN, JA, USER20 = _c.EN, _c.JA, _c.USER20
EN_LEGACY37 = _c.EN_LEGACY37
USER_CASES = _c.USER_CASES
KNOWLEDGE_CASES = _c.KNOWLEDGE_CASES
FMT_CASES = _c.FMT_CASES
GLOSS_STAB_CASES = _c.GLOSS_STAB_CASES
TRANSLATE3_CASES = _c.TRANSLATE3_CASES
GLOSSARY_TBL = _c.GLOSSARY_TBL
KNOWLEDGE_SRT = _c.KNOWLEDGE_SRT
GAME_TXT = _c.GAME_TXT
SHORT_VIDEO_TXT = _c.SHORT_VIDEO_TXT
NOTE, SHORT = _c.NOTE, _c.SHORT
FMT_TERMS = _c.FMT_TERMS
GLOSSARY_TARGETS = _c.GLOSSARY_TARGETS
