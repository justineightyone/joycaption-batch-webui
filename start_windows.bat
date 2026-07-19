@echo off
REM Full-quality bf16 mode (~18GB VRAM)
cd /d %~dp0
call venv\Scripts\activate
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
python app.py %*
pause
