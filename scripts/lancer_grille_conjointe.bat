@echo off
chcp 65001 > nul
echo ======================================================================
echo    CAMPAGNE CONJOINTE V2 COMPLETE : (Poids x Cache INT8/INT4/INT2)
echo    Contextes communs : 512 - 1024 - 2048 - 4096 - 8192
echo ======================================================================
echo.

cd /d "%USERPROFILE%\memoire-llm-gpu"
call env\Scripts\activate.bat

echo ======================================================================
echo [1/5] BLOC CONTEXTE 512 TOKENS
echo ======================================================================
:: Socle Poids INT4 avec variation du Cache (INT8, INT4, INT2)
python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int8 --flash-attention off --context-len 512
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int8 --flash-attention on  --context-len 512
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int4 --flash-attention off --context-len 512
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int4 --flash-attention on  --context-len 512
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int2 --flash-attention off --context-len 512
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int2 --flash-attention on  --context-len 512
call :pause 15

:: Test Poids INT8 (mesure reelle sur 16 Go, coupure OOM propre sur 8 Go)
python scripts\03_quant_conjointe_v2.py --quant int8 --kv-quant int4 --flash-attention off --context-len 512
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int8 --kv-quant int4 --flash-attention on  --context-len 512
call :pause 45

echo ======================================================================
echo [2/5] BLOC CONTEXTE 1024 TOKENS
echo ======================================================================
python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int8 --flash-attention off --context-len 1024
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int8 --flash-attention on  --context-len 1024
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int4 --flash-attention off --context-len 1024
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int4 --flash-attention on  --context-len 1024
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int2 --flash-attention off --context-len 1024
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int2 --flash-attention on  --context-len 1024
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int8 --kv-quant int4 --flash-attention off --context-len 1024
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int8 --kv-quant int4 --flash-attention on  --context-len 1024
call :pause 45

echo ======================================================================
echo [3/5] BLOC CONTEXTE 2048 TOKENS
echo ======================================================================
python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int8 --flash-attention off --context-len 2048
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int8 --flash-attention on  --context-len 2048
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int4 --flash-attention off --context-len 2048
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int4 --flash-attention on  --context-len 2048
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int2 --flash-attention off --context-len 2048
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int2 --flash-attention on  --context-len 2048
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int8 --kv-quant int4 --flash-attention off --context-len 2048
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int8 --kv-quant int4 --flash-attention on  --context-len 2048
call :pause 45

echo ======================================================================
echo [4/5] BLOC CONTEXTE 4096 TOKENS
echo ======================================================================
python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int8 --flash-attention off --context-len 4096
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int8 --flash-attention on  --context-len 4096
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int4 --flash-attention off --context-len 4096
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int4 --flash-attention on  --context-len 4096
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int2 --flash-attention off --context-len 4096
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int2 --flash-attention on  --context-len 4096
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int8 --kv-quant int4 --flash-attention off --context-len 4096
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int8 --kv-quant int4 --flash-attention on  --context-len 4096
call :pause 45

echo ======================================================================
echo [5/5] BLOC CONTEXTE 8192 TOKENS (Endurance long contexte)
echo ======================================================================
python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int8 --flash-attention off --context-len 8192
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int8 --flash-attention on  --context-len 8192
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int4 --flash-attention off --context-len 8192
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int4 --flash-attention on  --context-len 8192
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int2 --flash-attention off --context-len 8192
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int4 --kv-quant int2 --flash-attention on  --context-len 8192
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int8 --kv-quant int4 --flash-attention off --context-len 8192
call :pause 15

python scripts\03_quant_conjointe_v2.py --quant int8 --kv-quant int4 --flash-attention on  --context-len 8192
call :pause 60

echo ======================================================================
echo    CAMPAGNE CONJOINTE TERMINEE AVEC SUCCES !
echo    Fichier genere : results\results_v2_conjointe.csv
echo ======================================================================
pause
exit /b

:: Petite pause inter-iterations (refroidissement GPU)
:pause
timeout /t %~1 /nobreak >nul
goto :eof
