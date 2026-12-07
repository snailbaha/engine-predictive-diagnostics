@echo off
rem Запуск сервиса диагностики и веб-панели: http://localhost:8000
rem Окно нужно держать открытым на время демонстрации; остановка - Ctrl+C.
cd /d "%~dp0"
start "" http://localhost:8000
".venv\Scripts\python.exe" -m uvicorn engine_diag.api.app:app --host 127.0.0.1 --port 8000
pause
