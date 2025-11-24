@echo off
REM run_highmem.bat  - Start Ollama (optional) and Streamlit with recommended env vars for high-memory machine.
REM Usage: double-click or run from an elevated CMD/PowerShell in project folder.

REM -----------------------
REM CONFIGURE (edit if needed)
REM -----------------------
set OLLAMA_MODEL=mistral
set OLLAMA_BASE_URL=http://127.0.0.1:11434
set NUM_CTX=4096
set NUM_PREDICT=512
set RETRIEVE_K=7
set NUM_GPU=1
set EMBED_MODEL=all-mpnet-base-v2
set PERSIST_DIR=%CD%\chroma_db

REM Optionally set path to ollama.exe if not on PATH (uncomment and edit)
REM set OLLAMA_EXE="C:\Users\%USERNAME%\AppData\Local\Programs\Ollama\ollama.exe"

echo ===========================================
echo Odin Assistant (High-Memory) launcher
echo Model: %OLLAMA_MODEL%
echo CHROMA_DIR: %PERSIST_DIR%
echo ===========================================

REM ---------------
REM Start Ollama (optional)
REM ---------------
REM If ollama is on your PATH or OLLAMA_EXE is set, this will attempt to start it in a new window.
REM If you prefer to start Ollama manually, skip this block.

where ollama >nul 2>&1
if %ERRORLEVEL% == 0 (
    echo Ollama found on PATH. Attempting to ensure model is pulled...
    start "Ollama Pull" cmd /k "ollama pull %OLLAMA_MODEL% & echo pulled %OLLAMA_MODEL% & pause"
    timeout /t 2 >nul
    echo Starting Ollama serve in new window...
    start "Ollama Serve" cmd /k "ollama serve --host 127.0.0.1 --port 11434"
) else (
    REM If OLLAMA_EXE was set, try that
    if defined OLLAMA_EXE (
        echo Starting Ollama using %OLLAMA_EXE%...
        start "Ollama Serve" cmd /k "%OLLAMA_EXE% serve --host 127.0.0.1 --port 11434"
    ) else (
        echo Ollama not found on PATH. Please start Ollama manually if you want local LLM.
    )
)

REM ---------------
REM Activate venv and launch Streamlit
REM ---------------
REM Note: this opens a new cmd window that activates the venv and runs streamlit.
REM Edit the path to your venv's Scripts\activate.bat if different.

if exist ".venv\Scripts\activate.bat" (
    echo Found .venv - will use it.
    start "Streamlit" cmd /k ".venv\Scripts\activate.bat && set OLLAMA_MODEL=%OLLAMA_MODEL% && set OLLAMA_BASE_URL=%OLLAMA_BASE_URL% && set NUM_CTX=%NUM_CTX% && set NUM_PREDICT=%NUM_PREDICT% && set RETRIEVE_K=%RETRIEVE_K% && set NUM_GPU=%NUM_GPU% && streamlit run app.py"
) else (
    echo .venv not found. Make sure you activate your environment, then run:
    echo    set OLLAMA_MODEL=%OLLAMA_MODEL%
    echo    set OLLAMA_BASE_URL=%OLLAMA_BASE_URL%
    echo    set NUM_CTX=%NUM_CTX%
    echo    set NUM_PREDICT=%NUM_PREDICT%
    echo    set RETRIEVE_K=%RETRIEVE_K%
    echo    set NUM_GPU=%NUM_GPU%
    echo    streamlit run app.py
    pause
)

echo Launcher completed.
exit /b 0
