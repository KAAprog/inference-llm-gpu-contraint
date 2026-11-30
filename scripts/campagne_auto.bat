@echo off
chcp 65001 > nul
:: ---------------------------------------------------------------------------
:: campagne_auto.bat — point d'entree unique pour le superviseur distant
::   %1 = phase (1, 2, 3, all)   %2 = "dry" pour un simple dry-run
:: Se place toujours dans son propre dossier -> robuste a l'appel par SSH.
:: ---------------------------------------------------------------------------
set PHASE=%1
if "%PHASE%"=="" set PHASE=all
set MODE=%2

cd /d "%~dp0"
call env\Scripts\activate.bat

if /i "%MODE%"=="dry" (
    python scripts\run_campaign.py --phase %PHASE% --dry-run
) else (
    python scripts\run_campaign.py --phase %PHASE% --gpu-wait 480 --timeout 90
)
exit /b %ERRORLEVEL%
