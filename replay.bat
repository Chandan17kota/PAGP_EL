@echo off
rem TierMind-GPU offline replay: serves the built frontend with the bundled demo experiments only.
rem No Python engine is used; live simulation buttons are disabled and every number is a recorded replay.
setlocal
cd /d "%~dp0frontend"
if not exist "dist\index.html" (
  echo [setup] building the frontend ...
  if not exist node_modules call npm install || exit /b 1
  call npm run build || exit /b 1
)
echo Offline replay: http://127.0.0.1:4173
start "" http://127.0.0.1:4173
call npx vite preview --host 127.0.0.1 --port 4173 --strictPort
