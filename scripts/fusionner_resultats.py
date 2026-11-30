"""fusionner_resultats.py — Fusionne les CSV des differentes machines

Lit les 3 CSV officiels dans UN ou PLUSIEURS dossiers (un par machine),
les empile, supprime les doublons (une meme config ne doit apparaitre qu'une
fois par machine) et produit results/results_v2_global.csv.

Usage :
  python fusionner_resultats.py KAAYNOS/results FRANCIS/results
  python fusionner_resultats.py results                       # un seul dossier

Sortie :
  results/results_v2_global.csv  (colonnes identiques a celles des scripts)
"""

import csv
import sys
from pathlib import Path

CSV_OFFICIELS = [
    "results_v2_poids.csv",
    "results_v2_cache.csv",
    "results_v2_conjointe.csv",
]

# Une configuration = ces colonnes. eval_tokens/VRAM/mesures peuvent varier,
# l'identite de la configuration non.
CLE_CONFIG = [
    "machine",
    "weight_quantization",
    "kv_quantization",
    "flash_attention",
    "context_length",
]

SORTIE = Path("results/results_v2_global.csv")


def lire_csv(path: Path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        champs = reader.fieldnames or []
        lignes = [dict(row) for row in reader]
    return champs, lignes


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    dossier_sortie = SORTIE.parent
    dossier_sortie.mkdir(exist_ok=True)

    global_champs = None
    vus = set()
    fusion = []
    doublons = 0
    fichiers_absents = []

    for arg in sys.argv[1:]:
        dossier = Path(arg)
        if not dossier.is_dir():
            print(f"[AVERTISSEMENT] Dossier introuvable : {dossier}")
            continue

        for nom in CSV_OFFICIELS:
            path = dossier / nom
            if not path.exists():
                fichiers_absents.append(str(path))
                continue

            champs, lignes = lire_csv(path)

            # Le schema doit etre identique partout (12 colonnes)
            if global_champs is None:
                global_champs = champs
            elif champs != global_champs:
                print(f"[ERREUR] Schema different dans {path}")
                print(f"   attendu : {global_champs}")
                print(f"   trouve  : {champs}")
                print("   -> supprimez les anciens CSV (format v1 a 10 colonnes).")
                sys.exit(1)

            ajout = 0
            for row in lignes:
                cle = tuple(row.get(c, "") for c in CLE_CONFIG)
                if cle in vus:
                    doublons += 1
                    continue
                vus.add(cle)
                fusion.append(row)
                ajout += 1
            print(f"  {path} : {ajout} ligne(s) retenue(s) / {len(lignes)} lue(s)")

    if global_champs is None:
        print("[ERREUR] Aucun CSV officiel trouve. Verifiez les dossiers passes en argument.")
        sys.exit(1)

    # Tri lisible : machine, puis type de phase, contexte croissant
    def tri(row):
        phase = 0 if row["weight_quantization"] != "fp16" or row["kv_quantization"] == "fp16" else 1
        try:
            ctx = int(row["context_length"])
        except (ValueError, TypeError):
            ctx = 0
        return (row["machine"], row["weight_quantization"], row["kv_quantization"], ctx)

    fusion.sort(key=tri)

    with open(SORTIE, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=global_champs)
        writer.writeheader()
        writer.writerows(fusion)

    print()
    print("=" * 70)
    print(f"FUSION TERMINEE -> {SORTIE}")
    print(f"  Lignes uniques : {len(fusion)}")
    print(f"  Doublons ignores : {doublons}")
    print("=" * 70)

    # Recomptage par machine
    par_machine = {}
    for row in fusion:
        par_machine[row["machine"]] = par_machine.get(row["machine"], 0) + 1
    for machine, n in sorted(par_machine.items()):
        print(f"  {machine:<25} {n} config(s)")

    if fichiers_absents:
        print()
        print("Fichiers absents (normal si une phase n'a pas tourne sur cette machine) :")
        for p in fichiers_absents:
            print(f"  - {p}")


if __name__ == "__main__":
    main()
