# Tue UNIQUEMENT les processus appartenant a la campagne du memoire.
# Les autres becs de ce serveur (jupyter, run_eval_grid.py, ...) sont epargnes.
$mesScripts = @(
    'run_campaign.py',
    '01_quant_poids.py',
    '02_quant_cache_v2.py',
    '03_quant_conjointe_v2.py',
    'campagne_auto.bat',
    'v3_run_campaign.py',
    'v3_benchmark.py',
    'v3_verify_ppl.py',
    'v3_campagne_auto.bat'
)

$tue = 0
$orphelins = Get-CimInstance Win32_Process | Where-Object {
    $cl = $_.CommandLine
    if (-not $cl) { return $false }
    foreach ($n in $mesScripts) {
        if ($cl -like "*$n*") { return $true }
    }
    return $false
}

foreach ($p in $orphelins) {
    Write-Output ("ORPHELIN PID=" + $p.ProcessId + " : " + $p.CommandLine)
    try {
        Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop
        $tue++
    } catch {
        Write-Output ("  impossible de tuer : " + $_.Exception.Message)
    }
}

if ($tue -eq 0) { Write-Output "aucun orphelin" } else { Write-Output "termine : $tue processus arrete(s)" }
