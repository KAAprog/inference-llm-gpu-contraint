#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# v3_superviser.sh — relance automatique SSH pour la campagne V3
#
# Usage :
#   ./scripts/v3_superviser.sh                   # 16gb + 8gb_sim (station 16 Go)
#   ./scripts/v3_superviser.sh 8gb_real          # portable 8 Go
#   ./scripts/v3_superviser.sh all 60            # pause 60s entre tentatives
# ---------------------------------------------------------------------------

set -u

TIER="${1:-all}"
ATTENTE="${2:-30}"
GRID="${3:-train}"
HOST="${HOST:-yawen@192.168.1.162}"
PROJET="${PROJET:-C:/Users/yawen/memoire-llm-gpu}"
LOG_LOCAL="${LOG_LOCAL:-campagne_v3_supervision.log}"
MAX_SANS_PROGRES=3
CODE_GPU_OCCUPE=3

SSH_OPTS=(-o ConnectTimeout=20
          -o ServerAliveInterval=30
          -o ServerAliveCountMax=6
          -o StrictHostKeyChecking=accept-new
          -o BatchMode=yes)

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_LOCAL"; }

ssh_bref() { timeout 300 ssh "${SSH_OPTS[@]}" "$HOST" "$1" 2>/dev/null; }
ssh_long() { ssh "${SSH_OPTS[@]}" "$HOST" "$1" 2>/dev/null; }

restants() {
    local out somme
    out=$(ssh_bref "$PROJET/scripts/v3_campagne_auto.bat $TIER $GRID dry") || { echo -1; return; }
    somme=$(printf '%s\n' "$out" | grep -aoE 'a faire : [0-9]+' | grep -aoE '[0-9]+' | tr '\n' '+' | sed 's/+$//')
    [ -z "$somme" ] && { echo -1; return; }
    echo $((somme))
}

nettoyer() {
    local out
    out=$(ssh_bref "powershell -NoProfile -ExecutionPolicy Bypass -File $PROJET/scripts/nettoyer.ps1") || return 0
    printf '%s\n' "$out" | grep -q "^ORPHELIN" || return 0
    log "Processus orphelin(s) arrêté(s) :"
    printf '%s\n' "$out" | grep "^ORPHELIN" | while IFS= read -r l; do log "  $l"; done
    sleep 5
}

lancer() {
    ssh_long "$PROJET/scripts/v3_campagne_auto.bat $TIER $GRID"
}

log "=========================================================="
log "SUPERVISION V3 — tier=$TIER grid=$GRID serveur=$HOST"
log "=========================================================="

sans_progres=0
tentatives=0

trap 'log "Arrêt demandé (Ctrl+C). Reprise possible au lancement suivant."; exit 130' INT TERM

while true; do
    r=$(restants)

    if [ "$r" -eq 0 ]; then
        log "TERMINÉ : plus aucune configuration à faire (tier=$TIER, grid=$GRID)."
        exit 0
    fi

    if [ "$r" -lt 0 ]; then
        log "Serveur injoignable ou dry-run en échec -> nouvel essai dans ${ATTENTE}s"
        sleep "$ATTENTE"
        continue
    fi

    tentatives=$((tentatives + 1))
    nettoyer
    log "Lancement n.$tentatives — $r configuration(s) restantes"

    lancer
    rc=$?

    r2=$(restants)
    if [ "$r2" -lt 0 ]; then
        sans_progres=0
        log "Serveur injoignable après session (code $rc) -> nouvel essai dans ${ATTENTE}s"
        sleep "$ATTENTE"
        continue
    fi

    if [ "$r2" -eq 0 ]; then
        log "TERMINÉ : plus aucune configuration à faire (tier=$TIER, grid=$GRID)."
        exit 0
    fi

    if [ $rc -eq $CODE_GPU_OCCUPE ]; then
        sans_progres=0
        log "GPU occupé par un autre travail -> nouvel essai dans 180s ($r2 restantes)"
        sleep 180
        continue
    fi

    if [ "$r2" -lt "$r" ]; then
        sans_progres=0
        log "Progrès : $r -> $r2 restante(s) (code $rc) -> relance dans ${ATTENTE}s"
    else
        sans_progres=$((sans_progres + 1))
        log "Aucun progrès ($r2 restantes, essai $sans_progres/$MAX_SANS_PROGRES, code $rc)"
        if [ $sans_progres -ge $MAX_SANS_PROGRES ]; then
            log "ARRÊT : $MAX_SANS_PROGRES tentatives consécutives sans progrès."
            exit 1
        fi
    fi

    sleep "$ATTENTE"
done
