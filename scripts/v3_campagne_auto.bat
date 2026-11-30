@echo off
chcp 65001 > nul
:: ---------------------------------------------------------------------------
:: v3_campagne_auto.bat — point d'entree unique V3 pour le superviseur distant
::   %1 = palier (16gb, 8gb_sim, 8gb_real, all)
::   %2 = "dry" pour un simple dry-run, ou "val" pour la grille de validation
::   %3 = "dry" si %2="val"
:: ---------------------------------------------------------------------------
set TIER=%1
if "%TIER%"=="" set TIER=all
set OPT2=%2
set OPT3=%3

set GRID=train
set DRY_FLAG=

if /i "%OPT2%"=="dry" set DRY_FLAG=--dry-run
if /i "%OPT2%"=="val" set GRID=val
if /i "%OPT3%"=="dry" set DRY_FLAG=--dry-run

cd /d "%~dp0\.."
call env\Scripts\activate.bat

if "%DRY_FLAG%"=="" (
    python scripts\v3_run_campaign.py --tier %TIER% --grid %GRID% --gpu-wait 480 --timeout 90
) else (
    python scripts\v3_run_campaign.py --tier %TIER% --grid %GRID% %DRY_FLAG%
)
exit /b %ERRORLEVEL%
