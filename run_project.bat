@echo off
title Question 2 - Bayesian Belief Network & Markov Network Portal
color 0F
echo ============================================================================
echo   QUESTION 2 // BAYESIAN BELIEF NETWORK & UNDIRECTED MARKOV NETWORK STUDIO
echo ============================================================================
echo.
echo [1/3] Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not added to PATH.
    pause
    exit /b 1
)

echo [2/3] Installing dependencies from requirements.txt...
python -m pip install -r requirements.txt --quiet

echo [3/3] Launching local server at http://127.0.0.1:5000 ...
start "" http://127.0.0.1:5000
python app.py
pause
