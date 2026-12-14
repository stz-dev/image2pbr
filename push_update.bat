@echo off
cd /d "%~dp0"
call :main > push_log.txt 2>&1
(goto) 2>nul & del "%~f0"

:main
echo === Image2PBR: updating GitHub ===
git add -A -- . ":(exclude)push_update.bat" ":(exclude)push_log.txt" ":(exclude).venv" ":(exclude)output"
git commit -m "Palette editor: per-colour material table, eyedropper, custom colours; new README" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_01Gz6nrzr2cSeQyUk4ihVbPU"
git pull --rebase origin main
git push origin HEAD
echo PUSH_EXIT=%ERRORLEVEL%
git log --oneline -3
git status --short
exit /b
