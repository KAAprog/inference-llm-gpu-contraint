@echo off
chcp 65001 > nul
echo ======================================================================
echo    CAMPAGNE AUTOMATIQUE V2 : BASELINE DU KV-CACHE (Poids FP16)
echo    Contextes communs : 512 - 1024 - 2048 - 4096 - 8192
echo    Cache teste : INT8 (hqq) - INT4 (quanto) - INT2 (quanto)
echo ======================================================================
echo.

cd /d "%USERPROFILE%\memoire-llm-gpu"
call env\Scripts\activate.bat

echo ======================================================================
echo [1/5] BLOC CONTEXTE 512 TOKENS
echo ======================================================================
python scripts\02_quant_cache_v2.py --kv-quant int8 --flash-attention off --context-len 512
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int8 --flash-attention on  --context-len 512
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int4 --flash-attention off --context-len 512
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int4 --flash-attention on  --context-len 512
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int2 --flash-attention off --context-len 512
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int2 --flash-attention on  --context-len 512
call :pause 45

echo ======================================================================
echo [2/5] BLOC CONTEXTE 1024 TOKENS
echo ======================================================================
python scripts\02_quant_cache_v2.py --kv-quant int8 --flash-attention off --context-len 1024
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int8 --flash-attention on  --context-len 1024
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int4 --flash-attention off --context-len 1024
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int4 --flash-attention on  --context-len 1024
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int2 --flash-attention off --context-len 1024
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int2 --flash-attention on  --context-len 1024
call :pause 45

echo ======================================================================
echo [3/5] BLOC CONTEXTE 2048 TOKENS
echo ======================================================================
python scripts\02_quant_cache_v2.py --kv-quant int8 --flash-attention off --context-len 2048
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int8 --flash-attention on  --context-len 2048
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int4 --flash-attention off --context-len 2048
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int4 --flash-attention on  --context-len 2048
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int2 --flash-attention off --context-len 2048
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int2 --flash-attention on  --context-len 2048
call :pause 45

echo ======================================================================
echo [4/5] BLOC CONTEXTE 4096 TOKENS
echo ======================================================================
python scripts\02_quant_cache_v2.py --kv-quant int8 --flash-attention off --context-len 4096
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int8 --flash-attention on  --context-len 4096
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int4 --flash-attention off --context-len 4096
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int4 --flash-attention on  --context-len 4096
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int2 --flash-attention off --context-len 4096
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int2 --flash-attention on  --context-len 4096
call :pause 45

echo ======================================================================
echo [5/5] BLOC CONTEXTE 8192 TOKENS (Endurance long contexte)
echo ======================================================================
python scripts\02_quant_cache_v2.py --kv-quant int8 --flash-attention off --context-len 8192
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int8 --flash-attention on  --context-len 8192
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int4 --flash-attention off --context-len 8192
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int4 --flash-attention on  --context-len 8192
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int2 --flash-attention off --context-len 8192
call :pause 15

python scripts\02_quant_cache_v2.py --kv-quant int2 --flash-attention on  --context-len 8192
call :pause 60

echo ======================================================================
echo    CAMPAGNE CACHE TERMINEE AVEC SUCCES !
echo    Fichier genere : results\results_v2_cache.csv
echo    Baseline cache FP16 = lignes quant=fp16 kv=fp16 de results_v2_poids.csv
echo ======================================================================
pause
exit /b

:: Petite pause inter-iterations (refroidissement GPU)
:pause
timeout /t %~1 /nobreak >nul
goto :eof
