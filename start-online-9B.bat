@echo off
chcp 65001 >nul
cd /d %~dp0
if not exist .venv\Scripts\python.exe (
  echo [live-caption] .venv not found. Run setup.bat first.
  pause
  exit /b 1
)
REM llama.cpp: use the build on PATH when llama\ is not bundled.
if not exist "llama\llama-server.exe" if not defined LLAMA_SERVER for %%I in (llama-server.exe) do set "LLAMA_SERVER=%%~$PATH:I"
rem Real-time translate to Chinese with the ONLINE bilibili Index-Translate 9B model.
rem ASR still runs locally on llama.cpp. Only translation goes over HTTP, so no local
rem translation server is started and no VRAM is spent on one: the local 3-model setup
rem used about 1.4GB for translation, this bat uses 0.
rem
rem Why 9B. Same corpus as the local models, EN 34 / JA 15 / 20 real subtitle lines:
rem   2B    EN 33/34  JA 11/15  ~240ms
rem   9B    EN 34/34  JA 14/15  ~345ms   this bat
rem   35B   EN 34/34  JA 15/15  ~600ms
rem On 8 hand-checked idiom traps in real subtitles the 9B with context scored 8/8
rem while the 35B scored 6/8, so 9B is the sweet spot: 0.35s and no VRAM cost.
rem
rem Context. --tr-api index uses multi-turn messages: user = previous source line,
rem assistant = previous translation, then the current line. Do NOT stuff the
rem previous translation into the user prompt. That makes the model copy it back
rem instead of translating (measured on 20 lines: 2B 14/20, 9B 8/20, 35B 5/20).
rem Multi-turn is 0/20 on all three and does fix real errors (G2 gains
rem "with those people", V4 stops being "ended up dead").
rem
rem Privacy. Every transcribed sentence is sent to index-translate.bilibili.com.
rem Do not use this bat for confidential or pre-release material.
rem The endpoint is free, needs no API key, and publishes no quota. If it is down or
rem rate limited you just get no translation line; subtitles keep working. Go back to
rem one of the local bats when you need to be offline.
rem Do not add multi-word English idioms to glossary.txt for this mode: index takes no
rem system prompt, so terms can only be PRE-SUBSTITUTED in the source, which breaks
rem grammar. Single words and names are fine.
.venv\Scripts\python.exe live_caption.py --out transcript.txt --translate --tr-api index --tr-api-model Index-Translate-9B --model models\Qwen3-ASR-1.7B-q5_k.gguf --mmproj models\mmproj-Qwen3-ASR-1.7B-Q8_0.gguf %*
