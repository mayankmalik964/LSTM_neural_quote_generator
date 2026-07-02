@echo off
title Neural Quote Generator
color 0B

echo.
echo  ========================================
echo     ⚡ Neural Quote Generator ⚡
echo     LSTM-Powered Text Synthesis Engine
echo  ========================================
echo.
echo  Starting server... Please wait.
echo  ----------------------------------------

cd /d "%~dp0"

:: 1. Check if 'python -m streamlit' works directly
python -c "import streamlit" >nul 2>&1
if %errorlevel% equ 0 (
    echo  [Detected] Python with Streamlit on PATH.
    python -m streamlit run app.py --server.headless false --browser.gatherUsageStats false
    goto end
)

:: 2. Check if Anaconda's default path exists
if exist "%USERPROFILE%\anaconda3\python.exe" (
    echo  [Detected] Anaconda Python at %USERPROFILE%\anaconda3
    "%USERPROFILE%\anaconda3\python.exe" -m streamlit run app.py --server.headless false --browser.gatherUsageStats false
    goto end
)

:: 3. Check if Miniconda's default path exists
if exist "%USERPROFILE%\miniconda3\python.exe" (
    echo  [Detected] Miniconda Python at %USERPROFILE%\miniconda3
    "%USERPROFILE%\miniconda3\python.exe" -m streamlit run app.py --server.headless false --browser.gatherUsageStats false
    goto end
)

:: 4. Check if python is on PATH but maybe streamlit module isn't loaded correctly (try to install/run)
where python >nul 2>&1
if %errorlevel% equ 0 (
    echo  [Detected] Python on PATH, attempting module execution...
    python -m streamlit run app.py --server.headless false --browser.gatherUsageStats false
    goto end
)

echo.
echo  [ERROR] Could not locate a Python environment with Streamlit.
echo  Please run this app from your active Anaconda Prompt or terminal:
echo     streamlit run app.py
echo.

:end
pause
