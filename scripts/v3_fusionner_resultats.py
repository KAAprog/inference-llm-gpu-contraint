"""
v3_fusionner_resultats.py — Fusionne les CSV V3 des différentes machines/paliers.

Lit les fichiers `results_v3_*.csv` (hors `results_v3_global.csv`) dans un ou
plusieurs dossiers, déduplique sur la clé de configuration et produit
`results/results_v3_global.csv`.

Usage :
  python scripts/v3_fusionner_resultats.py results
  python scripts/v3_fusionner_resultats.py KAAYNOS/results FRANCIS/results
"""

import csv
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v3_config import V3_CSV_FIELDS  # noqa: E402

CLE_CONFIG = [
    "machine",
    "tier",
    "weight_quantization",
    "kv_quantization",
    "flash_attention",
    "context_length",
]

SORTIE = Path("results/results_v3_global.csv")


def lire_csv(path: Path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        champs = reader.fieldnames or []
        lignes = [dict(row) for row in reader]
    return champs, lignes


def merge_directories(dirs, output_path: Path = SORTIE) -> int:
    vus = set()
    fusion = []
    doublons = 0

    for arg in dirs:
        dossier = Path(arg)
        if not dossier.is_dir():
            print(f"[AVERTISSEMENT] Dossier introuvable : {dossier}")
            continue

        for path in sorted(dossier.glob("results_v3_*.csv")):
            if path.name == output_path.name:
                continue
            champs, lignes = lire_csv(path)
            if champs != V3_CSV_FIELDS:
                print(f"[ERREUR] Schéma V3 inattendu dans {path}")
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
            print(f"  {path} : {ajout} retenue(s) / {len(lignes)} lue(s)")

    if not fusion:
        print("[AVERTISSEMENT] Aucune ligne V3 trouvée.")
        return 0

    def tri(row):
        try:
            ctx = int(row["context_length"])
        except (ValueError, TypeError):
            ctx = 0
        return (
            row["machine"],
            row["tier"],
            row["kv_quantization"],
            str(row["flash_attention"]),
            ctx,
        )

    fusion.sort(key=tri)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=V3_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(fusion)

    print(f"[FUSION V3] {len(fusion)} ligne(s) -> {output_path} ({doublons} doublon(s) ignorés)")
    return len(fusion)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    merge_directories(sys.argv[1:])


if __name__ == "__main__":
    main()
