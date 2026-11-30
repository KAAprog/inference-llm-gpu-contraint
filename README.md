# Inférence LLM sur GPU contraint — V3

**Mémoire de Master II Recherche**
**Candidat :** KANA AZONGMO ADELINE (CM-UDS-21SCI0551)
**Direction :** Dr. YANKAM Yannick Florian — Université de Dschang / URFIA

---

## Problématique

L'inférence de *Meta-Llama-3.1-8B* (~15,5 Go en FP16) sur des GPU grand public (8–16 Go VRAM) se heurte à un double goulot d'étranglement :
1. **Saturation statique des poids** — dépend du palier matériel.
2. **Saturation dynamique du KV-cache** — croît linéairement avec la longueur de séquence $L_{ctx}$.

Le projet isole l'effet du **KV-cache quantifié (HQQ)** × **FlashAttention-2** sur deux paliers de VRAM à poids fixes.

---

## Hypothèses

| ID | Énoncé |
|----|--------|
| H1 | La quantification agressive du KV-cache (INT4/INT2 HQQ) réduit la VRAM mais son impact sur la latence est non monotone. |
| H2 | Les gains de FlashAttention-2 sont réduits ou annulés sous quantification agressive (overhead de désquantisation dans le chemin critique). |
| H3 | L'interaction KV-cache × FlashAttention est non additive (super-additive sur la VRAM, sous-additive sur le débit). |
| H4 | Une heuristique légère entraînée sur une grille restreinte prédit l'optimum sur des points non vus. |

---

## Architecture V3

```
inference-llm-gpu-contraint/
├── scripts/
│   ├── v3_config.py              # Constantes, paliers, schéma CSV, utilitaires
│   ├── v3_benchmark.py           # Banc d'essai unifié (HQQ, paliers simulés, PPL multi-segments)
│   ├── v3_verify_ppl.py          # Vérification FP16 : passe directe vs pas-à-pas
│   ├── v3_run_campaign.py        # Orchestrateur Python (reprise, GPU-wait, dry-run)
│   ├── v3_campagne_auto.bat      # Point d'entrée Windows / SSH
│   ├── v3_superviser.sh          # Superviseur SSH (Linux → station Windows)
│   ├── v3_fusionner_resultats.py # Fusion multi-machines → results_v3_global.csv
│   ├── v3_analyze_results.py     # ANOVA multifactorielle + 4 figures par palier
│   └── [scripts V2 archivés]     # 01–04 V2, run_campaign.py V2, .bat V2
├── results/
│   ├── results_v3_16gb.csv       # Palier 16 Go natif (poids FP16)
│   ├── results_v3_8gb_sim.csv    # Palier 8 Go simulé (poids INT4, fraction=0.5)
│   ├── results_v3_8gb_real.csv   # Portable 8 Go physique (poids INT4)
│   ├── results_v3_global.csv     # Fusion toutes machines / paliers
│   └── [résultats V2 archivés]
├── figures_memoire/
│   └── v3/                       # Figures et tableaux LaTeX V3
├── tests/
│   ├── test_v3_config.py         # 27 tests unitaires (sans GPU)
│   └── test_v3_benchmark_cpu.py  # 24 tests unitaires (sans GPU, stubs torch)
└── data/
    └── wikitext2.txt             # Corpus d'évaluation (non versionné, à fournir)
```

> [!NOTE]
> Le tag `v2.0` conserve l'intégralité de la campagne V2 (100 configurations, SERVER-KAAYNOS).

---

## Protocole V3

### Paliers et poids

| Palier | GPU | Poids | `memory_fraction` | Méthode |
|--------|-----|-------|-------------------|---------|
| `16gb` | Station RTX A4000 16 Go | FP16 | 1.0 | Natif, Sysmem Fallback désactivé |
| `8gb_sim` | Station RTX A4000 (simulation) | INT4 (NF4 BnB) | 0.5 | `torch.cuda.set_per_process_memory_fraction(0.5)` |
| `8gb_real` | Portable Ampere 8 Go | INT4 (NF4 BnB) | 1.0 | Natif |

> [!IMPORTANT]
> Désactiver le **Sysmem Fallback** dans le panneau NVIDIA (station 16 Go) avant la campagne `16gb` pour obtenir de vrais OOM CUDA au lieu d'un fallback PCIe silencieux.

### Grille de configurations

| Facteur | Niveaux |
|---------|---------|
| Poids | FP16 (palier 16gb) / INT4 (paliers 8gb) — **fixe** par palier |
| KV-cache (backend HQQ) | `fp16`, `int8`, `int4`, `int2` |
| FlashAttention | `off` (SDPA Math strict), `on` (FlashAttention-2 ou SDPA Flash) |
| Contexte | 512, 1024, 2048, 4096, 8192, **16384, 32768** tokens |

Soit **56 configurations × palier** (grille `train`).
Grille de validation harmonisée : `1536, 3072, 6144` tokens (option `--grid val`).

### Paramètres HQQ uniformisés

| Paramètre | Valeur |
|-----------|--------|
| `backend` | `hqq` (unifié — Quanto supprimé) |
| `nbits` | 8 / 4 / 2 selon le niveau |
| `axis_key` / `axis_value` | 1 |
| `q_group_size` | 64 |
| `residual_length` | 128 (derniers tokens conservés en FP16) |

### Évaluation de la perplexité

- **10 segments disjoints** de `context_len` tokens de WikiText-2 (moyenne ± écart-type).
- Fenêtre pas-à-pas : `PPL_EVAL_WINDOW = 256` derniers tokens (pré-remplissage du préfixe par blocs de 1024).
- Vérification d'équivalence FP16 (`v3_verify_ppl.py`) : passe directe vs pas-à-pas, tolérance relative $10^{-3}$.

---

## Installation (Windows — station GPU)

```bat
python -m venv env
env\Scripts\activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers bitsandbytes hqq accelerate
```

Placer le modèle dans `models\Meta-Llama-3.1-8B` ou définir la variable d'environnement :

```bat
set LLM_MODEL_PATH=D:\models\Meta-Llama-3.1-8B
```

---

## Utilisation

### Vérification d'équivalence PPL (avant la campagne)

```bat
python scripts\v3_verify_ppl.py --context-lens 512 1024 2048 --num-segments 3
```

### Dry-run (prévisualiser la grille)

```bat
python scripts\v3_run_campaign.py --tier all --dry-run
python scripts\v3_run_campaign.py --tier 16gb --grid val --dry-run
```

### Lancer la campagne complète

```bat
python scripts\v3_run_campaign.py --tier all --gpu-wait 60 --timeout 90
```

### Via superviseur SSH (depuis Linux)

```bash
HOST=yawen@192.168.1.162 PROJET=C:/Users/yawen/inference-llm-gpu-contraint \
  ./scripts/v3_superviser.sh all 30 train
```

### Fusionner les résultats multi-machines

```bash
python scripts/v3_fusionner_resultats.py results FRANCIS/results
```

### Analyse ANOVA et figures

```bash
python scripts/v3_analyze_results.py --csv results/results_v3_global.csv --out-dir figures_memoire/v3
```

---

## Tests unitaires

51 tests sans GPU (fonctions utilitaires, logique HQQ, I/O CSV) :

```bash
python -m pytest tests/ -v
```

---

## Évolutions V2 → V3

| Aspect | V2 | V3 |
|--------|----|----|
| Poids | Variable (facteur expérimental) | **Fixe par palier** (isolement KV-cache) |
| Backend KV-cache | HQQ (int8) + Quanto (int4, int2) | **HQQ unifié** (int2, int4, int8) |
| Paramètres HQQ journalisés | Non | Oui (`group_size`, `residual_length`, axes) |
| Modèle cible | Llama 3 8B (8k ctx max) | **Llama 3.1 8B** (128k ctx max) |
| Contextes | 512 → 8192 | **512 → 32768** (+ grille val 1536/3072/6144) |
| Paliers VRAM | Machine réelle uniquement | Réel + **simulation via `memory_fraction`** |
| Perplexité | 1 segment fixe (2048 tokens) | **N segments disjoints** (moy. ± écart-type) |
| Vérification PPL FP16 | Non | `v3_verify_ppl.py` |
| Détection Sysmem Fallback | Non | `vram_reserved_mb` + statut `OOM_SYSMEM_FALLBACK` |
| Tests unitaires | Non | **51 tests (pytest, sans GPU)** |
| Schéma CSV | 12 colonnes | **29 colonnes** (audit complet) |
