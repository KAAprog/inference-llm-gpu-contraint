#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# superviser_campagne.sh — relance automatique jusqu'a la fin de la campagne
#
# Se connecte au serveur en SSH, lance le script de campagne, et recommence
# en cas de coupure reseau, de coupure electrique ou de plantage.
# S'arrete tout seul quand il n'y a plus aucune configuration a faire.
#
# Usage :
#   ./superviser_campagne.sh                # campagne totale (phases 1,2,3)
#   ./superviser_campagne.sh 1              # phase 1 uniquement
#   ./superviser_campagne.sh all 60         # avec 60 s entre chaque tentative
#
# Arret propre : Ctrl+C
# ---------------------------------------------------------------------------

set -u

PHASE="${1:-all}"
ATTENTE="${2:-30}"
HOST="${HOST:-yawen@192.168.1.162}"
PROJET="${PROJET:-C:/Users/yawen/memoire-llm-gpu}"
LOG_LOCAL="${LOG_LOCAL:-campagne_supervision.log}"
MAX_SANS_PROGRES=3          # arret si l'avancement ne bouge plus 3 fois de suite
CODE_GPU_OCCUPE=3            # run_campaign.py a abandonne car le GPU est pris

SSH_OPTS=(-o ConnectTimeout=20
          -o ServerAliveInterval=30
          -o ServerAliveCountMax=6
          -o StrictHostKeyChecking=accept-new
          -o BatchMode=yes)

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_LOCAL"; }

# Appel SSH non-interactif pour les verifications rapides (dry-run, tasklist).
# NB : pas de cmd /c ni de quotes imbriquees — Windows OpenSSH les altere.
#      On appelle le .bat par son chemin complet (il se place tout seul).
ssh_bref() { timeout 300 ssh "${SSH_OPTS[@]}" "$HOST" "$1" 2>/dev/null; }

# Appel SSH long : le lancement de campagne dure des HEURES, donc pas de
# timeout local. Une connexion morte est detectee par ServerAliveInterval
# (~3 min) et ssh sort tout seul avec un code d'erreur.
ssh_long() { ssh "${SSH_OPTS[@]}" "$HOST" "$1" 2>/dev/null; }

# Nombre de configurations restantes pour la phase demandee.
# Renvoie -1 si le serveur est injoignable (on reessayera).
restants() {
    local out somme
    out=$(ssh_bref "$PROJET/campagne_auto.bat $PHASE dry") || { echo -1; return; }
    somme=$(printf '%s\n' "$out" | grep -aoE 'a faire : [0-9]+' | grep -aoE '[0-9]+' | tr '\n' '+' | sed 's/+$//')
    [ -z "$somme" ] && { echo -1; return; }
    echo $((somme))
}

# Nettoie un eventuel processus orphelin pour ne jamais avoir 2 ecrivains
# dans le meme CSV.
# IMPORTANT : on ne tue que nos propres scripts (nettoyer.ps1). Un simple
# "taskkill /im python.exe" emporterait aussi jupyter et run_eval_grid.py,
# c'est-a-dire les autres travaux de la machine.
nettoyer() {
    local out
    out=$(ssh_bref "powershell -NoProfile -ExecutionPolicy Bypass -File $PROJET/nettoyer.ps1") || return 0
    printf '%s\n' "$out" | grep -q "^ORPHELIN" || return 0
    log "Processus orphelin de la campagne arrete(s) :"
    printf '%s\n' "$out" | grep "^ORPHELIN" | while IFS= read -r l; do log "  $l"; done
    sleep 5
}

lancer() {
    ssh_long "$PROJET/campagne_auto.bat $PHASE"
}

# ---------------------------------------------------------------------------
log "=========================================================="
log "SUPERVISION DE CAMPAGNE — phase=$PHASE serveur=$HOST"
log "Journal distant : $PROJET/results/campaign.log"
log "=========================================================="

sans_progres=0
tentatives=0

trap 'log "Arret demande (Ctrl+C). Le CSV est sauvegarde, la reprise se fera au lancement suivant."; exit 130' INT TERM

while true; do
    r=$(restants)

    if [ "$r" -eq 0 ]; then
        log "TERMINE : plus aucune configuration a faire (phase $PHASE)."
        exit 0
    fi

    if [ "$r" -lt 0 ]; then
        log "Serveur injoignable ou dry-run en echec -> nouvel essai dans ${ATTENTE}s"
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
        log "Serveur injoignable apres la session (code $rc) -> nouvel essai dans ${ATTENTE}s"
        sleep "$ATTENTE"
        continue
    fi

    if [ "$r2" -eq 0 ]; then
        log "TERMINE : plus aucune configuration a faire (phase $PHASE)."
        exit 0
    fi

    if [ $rc -eq $CODE_GPU_OCCUPE ]; then
        # run_campaign a attendu GPU_BUSY longtemps puis a abandonne sans rien
        # lancer : aucun risque d'OOM, on reessaie tranquillement.
        sans_progres=0
        log "GPU occupe par un autre travail -> nouvel essai dans ${ATTENTE}s ($r2 restantes)"
        sleep "$ATTENTE"
        continue
    fi

    if [ $rc -ne 0 ]; then
        # Session tuee par le reseau, le courant ou une deconnexion : ce n'est
        # PAS la faute du script. On ne compte pas ces cas dans le detecteur de
        # blocage, sinon trois coupures de nuit suffiraient a arreter la
        # campagne (c'est exactement ce qui s'est passe la nuit derniere).
        sans_progres=0
        log "Session interrompue (code $rc) — coupure reseau, electrique ou plantage."
        log "Reprise automatique dans ${ATTENTE}s (aucune mesure perdue)"
    elif [ "$r2" -ge "$r" ]; then
        # Session terminee NORMALEMENT mais rien n'a bouge : une configuration
        # echoue en boucle (erreur ignoree par run_campaign).
        sans_progres=$((sans_progres + 1))
        log "Attention : session terminee mais toujours $r2 configuration(s)"
        log "            restantes (essai $sans_progres/$MAX_SANS_PROGRES)"
        if [ "$sans_progres" -ge "$MAX_SANS_PROGRES" ]; then
            log "ERREUR : l'avancement est bloque sur $r2 configuration(s)."
            log "         Verifiez le journal distant : $PROJET/results/campaign.log"
            exit 1
        fi
    else
        sans_progres=0
        log "Session terminee normalement : $((r - r2)) configuration(s) enregistree(s)."
    fi

    sleep "$ATTENTE"
done
