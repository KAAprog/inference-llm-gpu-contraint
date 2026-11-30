"""
v3_config.py — Configuration partagée et schéma unifié du banc d'essai V3.

Alignements méthodologiques V3 :
- Poids fixés par palier de VRAM (FP16 sur 16 Go, INT4 sur 8 Go réel ou simulé).
- Simulation de palier via torch.cuda.set_per_process_memory_fraction()
  (note : cette limite porte sur l'allocateur PyTorch et n'inclut pas le contexte CUDA).
- Quantification du KV-cache unifiée sur HQQ (8, 4, 2 bits) vs FP16 natif,
  avec journalisation explicite de q_group_size, residual_length, axis_key, axis_value.
- Modèle cible par défaut : Meta-Llama-3.1-8B (contexte jusqu'à 32 768 tokens).
"""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List


DEFAULT_MODEL_PATH = os.environ.get(
    "LLM_MODEL_PATH",
    str(Path("models") / "Meta-Llama-3.1-8B"),
)
DEFAULT_WIKITEXT_PATH = str(Path("data") / "wikitext2.txt")

CONTEXT_LENGTHS: List[int] = [512, 1024, 2048, 4096, 8192, 16384, 32768]
VALIDATION_CONTEXT_LENGTHS: List[int] = [1536, 3072, 6144]
KV_LEVELS: List[str] = ["fp16", "int8", "int4", "int2"]
FLASH_LEVELS: List[bool] = [False, True]

WARMUP_RUNS = 1
NUM_REPETITIONS = 5
MAX_NEW_TOKENS = 128
COOLDOWN_SECONDS = 10

# Paramètres HQQ explicites (alignés avec transformers QuantizedCache)
HQQ_AXIS_KEY = 1
HQQ_AXIS_VALUE = 1
HQQ_GROUP_SIZE = 64
HQQ_RESIDUAL_LENGTH = 128

# Paramètres d'évaluation de perplexité multi-segments
PPL_NUM_SEGMENTS = 10
PPL_EVAL_WINDOW = 256
PPL_INIT_LEN = 64


@dataclass(frozen=True)
class TierSpec:
    """Décrit un palier matériel ou simulé."""

    name: str
    weight_quant: str
    memory_fraction: float
    default_vram_guard: str
    description: str


TIERS: Dict[str, TierSpec] = {
    "16gb": TierSpec(
        name="16gb",
        weight_quant="fp16",
        memory_fraction=1.0,
        default_vram_guard="off",
        description="Station 16 Go native (poids FP16, Sysmem Fallback désactivé)",
    ),
    "8gb_sim": TierSpec(
        name="8gb_sim",
        weight_quant="int4",
        memory_fraction=0.5,
        default_vram_guard="off",
        description="Palier 8 Go simulé sur GPU 16 Go via memory_fraction=0.5 (poids INT4)",
    ),
    "8gb_real": TierSpec(
        name="8gb_real",
        weight_quant="int4",
        memory_fraction=1.0,
        default_vram_guard="auto",
        description="GPU client 8 Go physique (poids INT4, garde-fou DWM actif)",
    ),
}


V3_CSV_FIELDS: List[str] = [
    "machine",
    "tier",
    "model_name",
    "physical_vram_mb",
    "memory_fraction",
    "effective_vram_mb",
    "weight_quantization",
    "kv_quantization",
    "kv_backend",
    "kv_group_size",
    "kv_residual_length",
    "kv_axis_key",
    "kv_axis_value",
    "flash_attention",
    "attn_impl_resolved",
    "context_length",
    "max_new_tokens",
    "num_generated_mean",
    "vram_inference_mb",
    "vram_reserved_mb",
    "ttft_ms_mean",
    "ttft_ms_std",
    "throughput_tok_s_mean",
    "throughput_tok_s_std",
    "perplexity_mean",
    "perplexity_std",
    "ppl_num_segments",
    "ppl_eval_window",
    "status",
]


def estimate_kv_cache_mb(
    total_seq_len: int,
    kv_quant: str,
    residual_length: int = HQQ_RESIDUAL_LENGTH,
) -> float:
    """Estime l'empreinte KV-cache (Mo) pour Llama 3 / 3.1 8B (GQA 8 têtes KV, 32 couches).

    En FP16, un token consomme 32 * 8 * 128 * 2 * 2 = 131 072 octets = 0,125 Mo.
    Avec HQQ, les `residual_length` derniers tokens restent en FP16 et le reste
    est compressé selon `nbits`.
    """
    fp16_mb_per_tok = 0.125
    ratios = {
        "fp16": 1.0,
        "int8": 0.5,
        "int4": 0.25,
        "int2": 0.125,
    }
    if kv_quant not in ratios:
        raise ValueError(f"Format de KV-cache inconnu : {kv_quant}")
    if kv_quant == "fp16":
        return total_seq_len * fp16_mb_per_tok

    res_tokens = min(total_seq_len, residual_length)
    quant_tokens = max(0, total_seq_len - res_tokens)
    return (res_tokens * fp16_mb_per_tok) + (quant_tokens * fp16_mb_per_tok * ratios[kv_quant])


def sample_std(values: List[float]) -> float:
    """Écart-type échantillonnal corrigé (Bessel, N - 1)."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return variance ** 0.5
