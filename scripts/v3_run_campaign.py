"""
v3_run_campaign.py — Orchestrateur de campagne V3.

Grille V3 par palier (poids fixés par le palier, variation KV-cache HQQ x FlashAttention) :
  - Palier 16gb     : poids FP16, memory_fraction=1.0
  - Palier 8gb_sim  : poids INT4, memory_fraction=0.5 (simulé sur carte 16 Go)
  - Palier 8gb_real : poids INT4, memory_fraction=1.0 (portable 8 Go physique)

Par défaut : 4 niveaux KV (fp16, int8, int4, int2) x 2 Flash (off, on) x 7 contextes
(512, 1024, 2048, 4096, 8192, 16384, 32768) = 56 configurations par palier.
Les contextes de validation harmonisés (1536, 3072, 6144) sont lançables via --grid val.
"""

import argparse
import csv
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v3_config import (  # noqa: E402
    CONTEXT_LENGTHS,
    DEFAULT_MODEL_PATH,
    DEFAULT_WIKITEXT_PATH,
    FLASH_LEVELS,
    KV_LEVELS,
    PPL_EVAL_WINDOW,
    PPL_NUM_SEGMENTS,
    TIERS,
    VALIDATION_CONTEXT_LENGTHS,
)

PAUSE_INTER_CONFIG = 15
PAUSE_INTER_BLOC = 45
PAUSE_FIN_TIER = 60

MY_MACHINE = socket.gethostname()
GPU_BUSY_MIB = 2000
CODE_GPU_OCCUPE = 3
RESULTS_DIR = Path("results")
LOG_FILE = RESULTS_DIR / "campaign_v3.log"


def find_base_dir() -> Path:
    """Racine du projet contenant scripts/ et results/."""
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent, here.parent.parent):
        if (candidate / "scripts").is_dir():
            return candidate
    return here.parent


def log(msg: str):
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def gpu_busy() -> bool:
    """Vérifie si le GPU est déjà occupé par un autre calcul lourd via nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        mems = [float(x.strip()) for x in out.stdout.strip().splitlines() if x.strip()]
        return max(mems) > GPU_BUSY_MIB if mems else False
    except Exception:
        return False


def wait_for_gpu(max_wait_min: int) -> bool:
    """Attend la libération du GPU jusqu'à `max_wait_min` minutes."""
    if max_wait_min <= 0:
        return True
    deadline = time.time() + max_wait_min * 60
    polls = 0
    while gpu_busy():
        if time.time() > deadline:
            log(f"[GPU] Toujours occupé après {max_wait_min} min -> abandon session.")
            return False
        polls += 1
        if polls == 1 or polls % 10 == 0:
            reste = int(max(0, deadline - time.time()) // 60)
            log(f"[GPU] Occupé, attente... ({reste} min restantes)")
        time.sleep(30)
    time.sleep(5)
    return True


def load_done(csv_path: Path, retry_oom: bool) -> Set[Tuple[str, str, str, str, bool, int]]:
    """Charge les configurations déjà acquises dans le CSV V3."""
    done: Set[Tuple[str, str, str, str, bool, int]] = set()
    if not csv_path.exists():
        return done
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                key = (
                    row["machine"],
                    row["tier"],
                    row["weight_quantization"],
                    row["kv_quantization"],
                    str(row["flash_attention"]).strip().lower() == "true",
                    int(row["context_length"]),
                )
            except (KeyError, ValueError, TypeError):
                continue
            status = str(row.get("status", "")).upper()
            if retry_oom and status.startswith("OOM"):
                continue
            done.add(key)
    return done


def build_grid(
    contexts: List[int],
    kv_levels: List[str],
    flash_levels: List[bool],
) -> List[Tuple[str, bool, int]]:
    """Construit la grille ordonnée bloc par bloc de contexte."""
    grid: List[Tuple[str, bool, int]] = []
    for ctx in contexts:
        for kv in kv_levels:
            for flash in flash_levels:
                grid.append((kv, flash, ctx))
    return grid


def run_one(
    tier_name: str,
    kv_quant: str,
    flash: bool,
    ctx: int,
    args,
    out_csv: Path,
) -> bool:
    cmd = [
        sys.executable,
        "scripts/v3_benchmark.py",
        "--tier",
        tier_name,
        "--kv-quant",
        kv_quant,
        "--flash-attention",
        "on" if flash else "off",
        "--context-len",
        str(ctx),
        "--model-path",
        args.model_path,
        "--wikitext-path",
        args.wikitext_path,
        "--ppl-segments",
        str(args.ppl_segments),
        "--ppl-eval-window",
        str(args.ppl_eval_window),
        "--output-csv",
        str(out_csv),
    ]
    if args.vram_guard:
        cmd += ["--vram-guard", args.vram_guard]
    if args.skip_ppl:
        cmd.append("--skip-ppl")

    log(f"--- tier={tier_name} | kv={kv_quant} | flash={flash} | ctx={ctx} ---")
    try:
        proc = subprocess.run(cmd, timeout=args.timeout * 60)
        if proc.returncode != 0:
            log(f"[ECHEC] code={proc.returncode} | ({tier_name}, {kv_quant}, {flash}, {ctx})")
            return False
        return True
    except subprocess.TimeoutExpired:
        log(f"[TIMEOUT] ({tier_name}, {kv_quant}, {flash}, {ctx}) après {args.timeout} min.")
        return False


def resolve_tiers(tier_arg: str) -> List[str]:
    if tier_arg == "all":
        return ["16gb", "8gb_sim"]
    return [tier_arg]


def resolve_contexts(grid_arg: str, custom_ctxs: List[int]) -> List[int]:
    if custom_ctxs:
        return custom_ctxs
    if grid_arg == "train":
        return list(CONTEXT_LENGTHS)
    if grid_arg == "val":
        return list(VALIDATION_CONTEXT_LENGTHS)
    return list(CONTEXT_LENGTHS) + list(VALIDATION_CONTEXT_LENGTHS)


def resolve_flash_levels(flash_arg: str) -> List[bool]:
    if flash_arg == "both":
        return list(FLASH_LEVELS)
    return [flash_arg == "on"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Orchestrateur de campagne V3")
    parser.add_argument(
        "--tier",
        choices=["16gb", "8gb_sim", "8gb_real", "all"],
        default="all",
        help="'all' exécute 16gb puis 8gb_sim (station 16 Go)",
    )
    parser.add_argument(
        "--grid",
        choices=["train", "val", "all"],
        default="train",
        help="train=[512..32768], val=[1536, 3072, 6144], all=les deux",
    )
    parser.add_argument("--context-lens", type=int, nargs="*", default=[])
    parser.add_argument("--flash-modes", choices=["both", "off", "on"], default="both")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--wikitext-path", default=DEFAULT_WIKITEXT_PATH)
    parser.add_argument("--vram-guard", choices=["off", "auto", "strict"], default=None)
    parser.add_argument("--ppl-segments", type=int, default=PPL_NUM_SEGMENTS)
    parser.add_argument("--ppl-eval-window", type=int, default=PPL_EVAL_WINDOW)
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--gpu-wait", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--retry-oom", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    base = find_base_dir()
    os.chdir(base)
    RESULTS_DIR.mkdir(exist_ok=True)

    tiers = resolve_tiers(args.tier)
    contexts = resolve_contexts(args.grid, args.context_lens)
    flash_levels = resolve_flash_levels(args.flash_modes)
    grid = build_grid(contexts, KV_LEVELS, flash_levels)

    log(f"Répertoire projet : {base}")

    for t_idx, tier_name in enumerate(tiers):
        spec = TIERS[tier_name]
        csv_name = (
            f"results_v3_{tier_name}.csv"
            if args.grid == "train"
            else f"results_v3_{tier_name}_{args.grid}.csv"
        )
        out_csv = RESULTS_DIR / csv_name
        done = load_done(out_csv, args.retry_oom)
        todo = [
            (kv, fl, ctx)
            for (kv, fl, ctx) in grid
            if (MY_MACHINE, tier_name, spec.weight_quant, kv, fl, ctx) not in done
        ]

        log("=" * 74)
        log(f"PALIER {tier_name.upper()} — {spec.description}")
        log(f"  CSV : {out_csv}")
        log(f"  Total : {len(grid)} | déjà faits : {len(grid) - len(todo)} | a faire : {len(todo)}")
        log("=" * 74)

        if args.dry_run:
            for kv, fl, ctx in todo:
                log(f"  [A FAIRE] tier={tier_name} poids={spec.weight_quant} kv={kv} flash={fl} ctx={ctx}")
            continue

        for i, (kv, fl, ctx) in enumerate(todo):
            if not wait_for_gpu(args.gpu_wait):
                log("Abandon de la session : la reprise se fera au lancement suivant.")
                sys.exit(CODE_GPU_OCCUPE)
            run_one(tier_name, kv, fl, ctx, args, out_csv)

            if i < len(todo) - 1:
                if ctx != todo[i + 1][2]:
                    log(f"[Pause] {PAUSE_INTER_BLOC}s (changement de contexte)")
                    time.sleep(PAUSE_INTER_BLOC)
                else:
                    time.sleep(PAUSE_INTER_CONFIG)

        if t_idx < len(tiers) - 1 and todo:
            log(f"[Pause] {PAUSE_FIN_TIER}s (fin du palier {tier_name})")
            time.sleep(PAUSE_FIN_TIER)

    log("Campagne V3 terminée.")


if __name__ == "__main__":
    main()
