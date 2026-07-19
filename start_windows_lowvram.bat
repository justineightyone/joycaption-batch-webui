@echo off
REM 4-bit NF4 mode (~7GB VRAM) - use this on smaller GPUs or when ComfyUI is also running
cd /d %~dp0
call venv\Scripts\activate
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
python app.py --nf4 %*
pause
