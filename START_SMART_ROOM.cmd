@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_smart_room.ps1" -Port 8080 -CameraIndex 1 -OpenDashboard
if errorlevel 1 pause
