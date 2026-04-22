@echo off
setlocal enabledelayedexpansion

set "OLLAMA_EXE=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if not exist "%OLLAMA_EXE%" set "OLLAMA_EXE=ollama"

:loop
curl -s http://127.0.0.1:11434/api/tags >nul 2>&1
if errorlevel 1 (
  echo [%date% %time%] Ollama not reachable. Starting...
  start "" "%OLLAMA_EXE%" serve
  timeout /t 5 /nobreak >nul
)

timeout /t 10 /nobreak >nul
goto loop
