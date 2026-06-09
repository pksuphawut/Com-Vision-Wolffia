@echo off
title Wolffia Coverage Monitor
cd /d "%~dp0"

echo ========================================
echo   Wolffia Coverage Monitor
echo   http://localhost:8501
echo ========================================
echo.

:: สร้าง credentials เพื่อข้าม email prompt
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
echo [general] > "%USERPROFILE%\.streamlit\credentials.toml"
echo email = "" >> "%USERPROFILE%\.streamlit\credentials.toml"

:: เปิด browser อัตโนมัติหลัง 3 วินาที
start /b timeout /t 3 /nobreak >nul && start http://localhost:8501

:: รัน Streamlit
python -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false --server.headless true

pause