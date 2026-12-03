@echo off
rem TierMind-GPU: one-click start on Windows.
rem   start.bat            build the frontend if needed, start the API + UI on http://127.0.0.1:8765
rem   start.bat --dev      also start the Vite dev server (hot reload) on http://127.0.0.1:5173
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [setup] creating .venv and installing Python dependencies ...
  python -m venv .venv || goto :fail
  ".venv\Scripts\python.exe" -m pip install -q -r requirements.txt || goto :fail
)
if not exist "parallel_engine\build\build_info.json" (
  echo [setup] compiling the native C++ evaluators ...
  ".venv\Scripts\python.exe" parallel_engine\build.py || echo [warn] native build failed: only E0 NumPy will be available
)
if not exist "frontend\dist\index.html" (
  where npm >nul 2>nul || (echo [error] Node.js/npm not found. Install Node 20+ or use replay.bat after building elsewhere. & goto :fail)
  echo [setup] building the frontend ...
  pushd frontend
  if not exist node_modules call npm install || (popd & goto :fail)
  call npm run build || (popd & goto :fail)
  popd
)
if "%1"=="--dev" (
  start "TierMind Vite dev server" cmd /k "cd /d %~dp0frontend && npm run dev -- --host 127.0.0.1"
  echo Dev UI: http://127.0.0.1:5173  (proxies /api to 8765)
)
echo TierMind-GPU: http://127.0.0.1:8765   (Ctrl+C to stop)
start "" http://127.0.0.1:8765
".venv\Scripts\python.exe" -m tiermind.api.server --port 8765
goto :eof

:fail
echo [error] start-up failed.
exit /b 1
