@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap.ps1"
set "ONBOARDING_EXIT=%ERRORLEVEL%"
if not "%ONBOARDING_EXIT%"=="0" pause
exit /b %ONBOARDING_EXIT%
