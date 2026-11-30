"""
v3_benchmark.py — Banc d'essai unifié V3 pour l'inférence LLM sur GPU contraint.

Différences clés par rapport à la V2 :
1. Poids fixés par palier VRAM (16gb -> fp16, 8gb_sim / 8gb_real -> int4).
2. Support des paliers simulés via torch.cuda.set_per_process_memory_fraction()
   avant toute allocation de tenseurs (n'inclut pas le contexte CUDA).
3. Quantification du KV-cache unifiée exclusivement sur HQQ (8, 4, 2 bits),
   avec journalisation de q_group_size, residual_length, axis_key, axis_value.
4. Génération contrainte à MAX_NEW_TOKENS (min_new_tokens=MAX_NEW_TOKENS) pour
   éviter les arrêts prématurés / débits nuls artificiels.
5. Perplexité calculée sur N segments disjoints de WikiText-2 (moyenne et
   écart-type) pour chaque longueur de contexte évaluée.
6. Détection explicite des vrais OOM CUDA et du dépassement Sysmem Fallback.
"""

import argparse
import csv
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.cache_utils import DynamicCache, QuantizedCache
from transformers.generation.streamers import BaseStreamer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v3_config import (  # noqa: E402
    COOLDOWN_SECONDS,
    DEFAULT_MODEL_PATH,
    DEFAULT_WIKITEXT_PATH,
    HQQ_AXIS_KEY,
    HQQ_AXIS_VALUE,
    HQQ_GROUP_SIZE,
    HQQ_RESIDUAL_LENGTH,
    MAX_NEW_TOKENS,
    NUM_REPETITIONS,
    PPL_EVAL_WINDOW,
    PPL_INIT_LEN,
    PPL_NUM_SEGMENTS,
    TIERS,
    V3_CSV_FIELDS,
    WARMUP_RUNS,
    estimate_kv_cache_mb,
    sample_std,
)

RESULTS_DIR = Path("results")


class FirstTokenStreamer(BaseStreamer):
    """Intercepte l'horodatage exact du premier token émis lors de generate()."""

    def __init__(self):
        self.first_token_time: Optional[float] = None
        self.is_prompt = True

    def put(self, value):
        if self.is_prompt:
            self.is_prompt = False
        elif self.first_token_time is None:
            torch.cuda.synchronize()
            self.first_token_time = time.perf_counter()

    def end(self):
        pass


class VramGuardError(RuntimeError):
    """Levée lorsque le garde-fou analytique anticipe un dépassement sur GPU d'affichage."""


def set_deterministic_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_cuda_memory_fraction(memory_fraction: float) -> Tuple[float, float]:
    """Configure la fraction mémoire PyTorch avant toute allocation CUDA.

    Retourne (physical_vram_mb, effective_vram_mb).
    Note : set_per_process_memory_fraction limite uniquement l'allocateur PyTorch
    et ne comptabilise pas le contexte CUDA (~300-500 Mo) ni les allocations externes.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("Aucun GPU CUDA détecté.")
    physical_vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
    if memory_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
    effective_vram_mb = physical_vram_mb * memory_fraction
    return physical_vram_mb, effective_vram_mb


def check_vram_safety(
    context_len: int,
    kv_quant: str,
    effective_vram_mb: float,
    guard_mode: str,
    residual_length: int = HQQ_RESIDUAL_LENGTH,
):
    """Vérifie la marge VRAM uniquement lorsque le garde-fou est actif."""
    if guard_mode == "off":
        return

    allocated_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    reserved_mb = torch.cuda.memory_reserved() / (1024 ** 2)
    active_mb = max(allocated_mb, reserved_mb)

    seuil_ratio = 0.88 if effective_vram_mb < 10000 else 0.98
    seuil_max_mb = effective_vram_mb * seuil_ratio
    kv_estime_mb = estimate_kv_cache_mb(
        context_len + MAX_NEW_TOKENS,
        kv_quant,
        residual_length=residual_length,
    )
    vram_totale_estimee = active_mb + kv_estime_mb

    print(
        f"[VRAM Guard] Active={active_mb:.1f} Mo (Alloc={allocated_mb:.1f}, "
        f"Reserv={reserved_mb:.1f}) | KV({kv_quant})~={kv_estime_mb:.1f} Mo | "
        f"Seuil={seuil_max_mb:.1f} Mo / {effective_vram_mb:.1f} Mo",
        flush=True,
    )

    if active_mb > seuil_max_mb or vram_totale_estimee > (effective_vram_mb * 0.99):
        raise VramGuardError(
            f"[VRAM Guard] Dépassement anticipé ({vram_totale_estimee:.1f} Mo > "
            f"{effective_vram_mb:.1f} Mo effectifs)."
        )


def get_kv_metadata(
    kv_quant: str,
    group_size: int = HQQ_GROUP_SIZE,
    residual_length: int = HQQ_RESIDUAL_LENGTH,
    axis_key: int = HQQ_AXIS_KEY,
    axis_value: int = HQQ_AXIS_VALUE,
) -> Dict[str, object]:
    if kv_quant == "fp16":
        return {
            "kv_backend": "native_fp16",
            "kv_group_size": 0,
            "kv_residual_length": 0,
            "kv_axis_key": 0,
            "kv_axis_value": 0,
        }
    return {
        "kv_backend": "hqq",
        "kv_group_size": group_size,
        "kv_residual_length": residual_length,
        "kv_axis_key": axis_key,
        "kv_axis_value": axis_value,
    }


def get_cache_config_dict(
    kv_quant: str,
    group_size: int = HQQ_GROUP_SIZE,
    residual_length: int = HQQ_RESIDUAL_LENGTH,
    axis_key: int = HQQ_AXIS_KEY,
    axis_value: int = HQQ_AXIS_VALUE,
) -> Dict[str, object]:
    """Configuration passée à model.generate() pour HQQ unifié."""
    if kv_quant == "fp16":
        return {}
    nbits_map = {"int8": 8, "int4": 4, "int2": 2}
    if kv_quant not in nbits_map:
        raise ValueError(f"Format de KV-cache inconnu : {kv_quant}")
    return {
        "cache_implementation": "quantized",
        "cache_config": {
            "backend": "hqq",
            "nbits": nbits_map[kv_quant],
            "axis_key": axis_key,
            "axis_value": axis_value,
            "q_group_size": group_size,
            "residual_length": residual_length,
        },
    }


def create_explicit_cache_object(
    kv_quant: str,
    model,
    group_size: int = HQQ_GROUP_SIZE,
    residual_length: int = HQQ_RESIDUAL_LENGTH,
    axis_key: int = HQQ_AXIS_KEY,
    axis_value: int = HQQ_AXIS_VALUE,
):
    """Instanciation explicite de Cache pour model.forward()."""
    if kv_quant == "fp16":
        return DynamicCache()
    nbits_map = {"int8": 8, "int4": 4, "int2": 2}
    if kv_quant not in nbits_map:
        raise ValueError(f"Format de KV-cache inconnu : {kv_quant}")
    return QuantizedCache(
        backend="hqq",
        config=model.config,
        nbits=nbits_map[kv_quant],
        axis_key=axis_key,
        axis_value=axis_value,
        q_group_size=group_size,
        residual_length=residual_length,
    )


def resolve_attention_backend(use_flash_attention: bool) -> Tuple[str, str]:
    """Configure le moteur d'attention et retourne (attn_implementation, label)."""
    try:
        import flash_attn  # noqa: F401
        has_flash_package = True
    except ImportError:
        has_flash_package = False

    if use_flash_attention:
        if has_flash_package:
            return "flash_attention_2", "flash_attention_2"
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(False)
        return "sdpa", "sdpa_flash"

    # Mode sans Flash strict : désactive Flash et Cutlass Memory-Efficient
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    return "sdpa", "sdpa_math"


def load_model_and_tokenizer(
    model_path: str,
    weight_quant: str,
    use_flash_attention: bool,
):
    """Charge le modèle avec les poids fixés par le palier et le moteur d'attention choisi."""
    attn_impl, attn_label = resolve_attention_backend(use_flash_attention)
    print(
        f"[load_model] Modèle={model_path} | Poids={weight_quant} | "
        f"Flash={use_flash_attention} ({attn_label})",
        flush=True,
    )

    common_kwargs = {
        "dtype": torch.float16,
        "device_map": "cuda",
        "attn_implementation": attn_impl,
    }
    if weight_quant == "fp16":
        model = AutoModelForCausalLM.from_pretrained(model_path, **common_kwargs)
    elif weight_quant == "int4":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            **common_kwargs,
        )
    elif weight_quant == "int8":
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            **common_kwargs,
        )
    else:
        raise ValueError(f"Quantification des poids inconnue : {weight_quant}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.generation_config.max_length = None
    model.eval()
    return model, tokenizer, attn_label


def build_prompt_ids(context_len: int, tokenizer) -> torch.Tensor:
    """Construit un prompt déterministe de exactement `context_len` tokens en O(N)."""
    base_text = (
        "The quick brown fox jumps over the lazy dog. "
        "Large language models require significant memory resources. "
    )
    base_ids = tokenizer.encode(base_text, add_special_tokens=False)
    if not base_ids:
        raise ValueError("Tokenizer returned empty base_ids.")
    repeats = (context_len // len(base_ids)) + 1
    full_ids = (base_ids * repeats)[:context_len]
    return torch.tensor([full_ids], dtype=torch.long, device="cuda")


def measure_single_run(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    kv_quant: str,
    group_size: int = HQQ_GROUP_SIZE,
    residual_length: int = HQQ_RESIDUAL_LENGTH,
    axis_key: int = HQQ_AXIS_KEY,
    axis_value: int = HQQ_AXIS_VALUE,
) -> Tuple[float, float, int]:
    """Mesure synchrone du TTFT, du débit de décodage et du nombre de tokens générés."""
    streamer = FirstTokenStreamer()
    cache_kwargs = get_cache_config_dict(
        kv_quant,
        group_size=group_size,
        residual_length=residual_length,
        axis_key=axis_key,
        axis_value=axis_value,
    )

    generate_kwargs = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "min_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
        "return_dict_in_generate": True,
        "output_scores": False,
        "streamer": streamer,
        **cache_kwargs,
    }

    torch.cuda.synchronize()
    t_start = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(input_ids, **generate_kwargs)
    torch.cuda.synchronize()
    t_end = time.perf_counter()

    t_first = streamer.first_token_time
    ttft_ms = (t_first - t_start) * 1000.0 if t_first else (t_end - t_start) * 1000.0
    num_generated = int(outputs.sequences.shape[1] - input_ids.shape[1])
    t_decoding = (t_end - t_first) if t_first else (t_end - t_start)
    throughput = (
        (num_generated - 1) / t_decoding
        if (t_decoding > 0 and num_generated > 1)
        else 0.0
    )
    return ttft_ms, throughput, num_generated


def load_wikitext_tokens(tokenizer, wikitext_path: str) -> torch.Tensor:
    """Charge et tokenise une seule fois le corpus WikiText-2."""
    if os.path.exists(wikitext_path):
        with open(wikitext_path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        print(
            f"[AVERTISSEMENT] Corpus introuvable ({wikitext_path}), "
            "utilisation d'un texte de repli.",
            flush=True,
        )
        text = (
            "Artificial intelligence requires efficient memory management for long contexts. "
            * 50000
        )
    encodings = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    return encodings.input_ids


def split_disjoint_segments(
    all_tokens: torch.Tensor,
    context_len: int,
    num_segments: int,
) -> List[torch.Tensor]:
    """Découpe le corpus en segments disjoints de longueur exacte `context_len`."""
    total_tokens = all_tokens.size(1)
    max_possible = total_tokens // context_len
    actual_segments = min(num_segments, max_possible)
    if actual_segments < num_segments:
        print(
            f"[AVERTISSEMENT] Corpus ({total_tokens} tokens) insuffisant pour "
            f"{num_segments} segments disjoints de {context_len} tokens -> "
            f"{actual_segments} segment(s) utilisé(s).",
            flush=True,
        )
    return [
        all_tokens[:, idx * context_len : (idx + 1) * context_len]
        for idx in range(actual_segments)
    ]


def evaluate_segment_perplexity(
    model,
    seg_ids: torch.Tensor,
    kv_quant: str,
    eval_window: int,
    group_size: int = HQQ_GROUP_SIZE,
    residual_length: int = HQQ_RESIDUAL_LENGTH,
    axis_key: int = HQQ_AXIS_KEY,
    axis_value: int = HQQ_AXIS_VALUE,
    chunk_size: int = 1024,
) -> float:
    """Évalue la perplexité autorégressive d'un segment avec cache quantifié.

    - Si `eval_window == 0` : évaluation pas à pas complète après amorce `PPL_INIT_LEN`.
    - Si `eval_window > 0` : pré-remplissage du préfixe [0 : L - eval_window] par
      blocs de `chunk_size` dans le cache quantifié (pour éviter les pics mémoire
      de préfill géants), puis décodage pas à pas sur les `eval_window` derniers
      tokens qui s'appuient sur l'intégralité du KV-cache quantifié.
    """
    seq_len = seg_ids.size(1)
    if eval_window <= 0 or eval_window >= seq_len - PPL_INIT_LEN:
        prefix_len = min(PPL_INIT_LEN, max(1, seq_len // 4))
    else:
        prefix_len = seq_len - eval_window

    cache = create_explicit_cache_object(
        kv_quant,
        model,
        group_size=group_size,
        residual_length=residual_length,
        axis_key=axis_key,
        axis_value=axis_value,
    )
    nlls: List[torch.Tensor] = []

    with torch.no_grad():
        past = cache
        last_logits = None
        for start in range(0, prefix_len, chunk_size):
            end = min(start + chunk_size, prefix_len)
            chunk = seg_ids[:, start:end].to("cuda")
            out = model(chunk, use_cache=True, past_key_values=past)
            past = out.past_key_values
            last_logits = out.logits[:, -1, :]

        # Premier token évalué : prédit par la dernière position du préfixe
        target_first = seg_ids[:, prefix_len].to("cuda")
        nlls.append(F.cross_entropy(last_logits, target_first))

        # Boucle autorégressive pas à pas sur la fenêtre d'évaluation
        for pos in range(prefix_len, seq_len - 1):
            token_in = seg_ids[:, pos : pos + 1].to("cuda")
            target_token = seg_ids[:, pos + 1].to("cuda")
            out = model(token_in, use_cache=True, past_key_values=past)
            nlls.append(F.cross_entropy(out.logits[:, -1, :], target_token))
            past = out.past_key_values

    ppl = torch.exp(torch.stack(nlls).mean()).item()
    del past, cache
    torch.cuda.empty_cache()
    return float(ppl)


def compute_multi_segment_perplexity(
    model,
    tokenizer,
    kv_quant: str,
    context_len: int,
    wikitext_path: str = DEFAULT_WIKITEXT_PATH,
    num_segments: int = PPL_NUM_SEGMENTS,
    eval_window: int = PPL_EVAL_WINDOW,
    group_size: int = HQQ_GROUP_SIZE,
    residual_length: int = HQQ_RESIDUAL_LENGTH,
    axis_key: int = HQQ_AXIS_KEY,
    axis_value: int = HQQ_AXIS_VALUE,
) -> Tuple[float, float, int, int]:
    """Calcule la perplexité (moyenne et écart-type) sur `num_segments` disjoints."""
    all_tokens = load_wikitext_tokens(tokenizer, wikitext_path)
    segments = split_disjoint_segments(all_tokens, context_len, num_segments)
    if not segments:
        raise ValueError(
            f"Aucun segment complet de {context_len} tokens disponible dans {wikitext_path}."
        )

    effective_window = (
        eval_window if (eval_window > 0 and eval_window < context_len - PPL_INIT_LEN)
        else max(1, context_len - min(PPL_INIT_LEN, max(1, context_len // 4)))
    )
    print(
        f"[compute_ppl] {len(segments)} segments disjoints x {context_len} tokens "
        f"(fenêtre pas-à-pas = {effective_window} tokens)...",
        flush=True,
    )

    ppls: List[float] = []
    for idx, seg in enumerate(segments, 1):
        seg_ppl = evaluate_segment_perplexity(
            model,
            seg,
            kv_quant=kv_quant,
            eval_window=eval_window,
            group_size=group_size,
            residual_length=residual_length,
            axis_key=axis_key,
            axis_value=axis_value,
        )
        ppls.append(seg_ppl)
        print(f"  Segment {idx}/{len(segments)} : PPL = {seg_ppl:.3f}", flush=True)

    mean_ppl = sum(ppls) / len(ppls)
    std_ppl = sample_std(ppls)
    print(
        f"[compute_ppl] Moyenne = {mean_ppl:.3f} ± {std_ppl:.3f} "
        f"(N={len(ppls)})",
        flush=True,
    )
    return mean_ppl, std_ppl, len(ppls), effective_window


def make_oom_result(
    machine: str,
    tier: str,
    model_name: str,
    physical_vram_mb: float,
    memory_fraction: float,
    effective_vram_mb: float,
    weight_quant: str,
    kv_quant: str,
    kv_meta: Dict[str, object],
    use_flash_attention: bool,
    attn_label: str,
    context_len: int,
    status: str,
    eval_window: int,
) -> Dict[str, object]:
    return {
        "machine": machine,
        "tier": tier,
        "model_name": model_name,
        "physical_vram_mb": round(physical_vram_mb, 1),
        "memory_fraction": memory_fraction,
        "effective_vram_mb": round(effective_vram_mb, 1),
        "weight_quantization": weight_quant,
        "kv_quantization": kv_quant,
        **kv_meta,
        "flash_attention": use_flash_attention,
        "attn_impl_resolved": attn_label,
        "context_length": context_len,
        "max_new_tokens": MAX_NEW_TOKENS,
        "num_generated_mean": "OOM",
        "vram_inference_mb": "OOM",
        "vram_reserved_mb": "OOM",
        "ttft_ms_mean": "OOM",
        "ttft_ms_std": "OOM",
        "throughput_tok_s_mean": "OOM",
        "throughput_tok_s_std": "OOM",
        "perplexity_mean": "OOM",
        "perplexity_std": "OOM",
        "ppl_num_segments": 0,
        "ppl_eval_window": eval_window,
        "status": status,
    }


def run_configuration(
    tier_name: str,
    kv_quant: str,
    use_flash_attention: bool,
    context_len: int,
    model_path: str = DEFAULT_MODEL_PATH,
    wikitext_path: str = DEFAULT_WIKITEXT_PATH,
    weight_quant_override: Optional[str] = None,
    memory_fraction_override: Optional[float] = None,
    vram_guard_mode: Optional[str] = None,
    group_size: int = HQQ_GROUP_SIZE,
    residual_length: int = HQQ_RESIDUAL_LENGTH,
    axis_key: int = HQQ_AXIS_KEY,
    axis_value: int = HQQ_AXIS_VALUE,
    ppl_segments: int = PPL_NUM_SEGMENTS,
    ppl_eval_window: int = PPL_EVAL_WINDOW,
    skip_ppl: bool = False,
) -> Dict[str, object]:
    """Exécute une configuration complète dans un processus isolé."""
    set_deterministic_seed(42)
    tier = TIERS[tier_name]
    weight_quant = weight_quant_override or tier.weight_quant
    memory_fraction = (
        memory_fraction_override
        if memory_fraction_override is not None
        else tier.memory_fraction
    )
    guard_mode = vram_guard_mode or tier.default_vram_guard

    machine = socket.gethostname()
    model_name = Path(model_path).name
    kv_meta = get_kv_metadata(
        kv_quant,
        group_size=group_size,
        residual_length=residual_length,
        axis_key=axis_key,
        axis_value=axis_value,
    )

    physical_vram_mb, effective_vram_mb = configure_cuda_memory_fraction(memory_fraction)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = None
    attn_label = "unresolved"
    try:
        model, tokenizer, attn_label = load_model_and_tokenizer(
            model_path=model_path,
            weight_quant=weight_quant,
            use_flash_attention=use_flash_attention,
        )
        check_vram_safety(
            context_len=context_len,
            kv_quant=kv_quant,
            effective_vram_mb=effective_vram_mb,
            guard_mode=guard_mode,
            residual_length=residual_length,
        )

        input_ids = build_prompt_ids(context_len, tokenizer)
        torch.cuda.reset_peak_memory_stats()

        print(f"[Warm-up] {WARMUP_RUNS} passe(s)...", flush=True)
        for _ in range(WARMUP_RUNS):
            measure_single_run(
                model,
                tokenizer,
                input_ids,
                kv_quant=kv_quant,
                group_size=group_size,
                residual_length=residual_length,
                axis_key=axis_key,
                axis_value=axis_value,
            )

        time.sleep(COOLDOWN_SECONDS)

        print(f"[Mesure] {NUM_REPETITIONS} répétitions...", flush=True)
        ttft_list: List[float] = []
        throughput_list: List[float] = []
        gen_counts: List[int] = []
        for rep in range(NUM_REPETITIONS):
            ttft, throughput, n_gen = measure_single_run(
                model,
                tokenizer,
                input_ids,
                kv_quant=kv_quant,
                group_size=group_size,
                residual_length=residual_length,
                axis_key=axis_key,
                axis_value=axis_value,
            )
            ttft_list.append(ttft)
            throughput_list.append(throughput)
            gen_counts.append(n_gen)
            print(
                f"  Rep {rep + 1}/{NUM_REPETITIONS} : TTFT={ttft:.1f} ms | "
                f"Débit={throughput:.2f} tok/s | Tokens={n_gen}",
                flush=True,
            )
            torch.cuda.synchronize()
            time.sleep(COOLDOWN_SECONDS)

        vram_inference_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        vram_reserved_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)

        # Détecte un éventuel débordement Sysmem Fallback non bloqué par le pilote
        if vram_inference_mb > effective_vram_mb * 1.02:
            raise RuntimeError(
                f"Sysmem Fallback détecté : {vram_inference_mb:.1f} Mo > "
                f"{effective_vram_mb:.1f} Mo effectifs"
            )

        if skip_ppl:
            ppl_mean, ppl_std, n_segs, used_window = 0.0, 0.0, 0, 0
        else:
            torch.cuda.empty_cache()
            ppl_mean, ppl_std, n_segs, used_window = compute_multi_segment_perplexity(
                model,
                tokenizer,
                kv_quant=kv_quant,
                context_len=context_len,
                wikitext_path=wikitext_path,
                num_segments=ppl_segments,
                eval_window=ppl_eval_window,
                group_size=group_size,
                residual_length=residual_length,
                axis_key=axis_key,
                axis_value=axis_value,
            )

        return {
            "machine": machine,
            "tier": tier_name,
            "model_name": model_name,
            "physical_vram_mb": round(physical_vram_mb, 1),
            "memory_fraction": memory_fraction,
            "effective_vram_mb": round(effective_vram_mb, 1),
            "weight_quantization": weight_quant,
            "kv_quantization": kv_quant,
            **kv_meta,
            "flash_attention": use_flash_attention,
            "attn_impl_resolved": attn_label,
            "context_length": context_len,
            "max_new_tokens": MAX_NEW_TOKENS,
            "num_generated_mean": round(sum(gen_counts) / len(gen_counts), 1),
            "vram_inference_mb": round(vram_inference_mb, 1),
            "vram_reserved_mb": round(vram_reserved_mb, 1),
            "ttft_ms_mean": round(sum(ttft_list) / len(ttft_list), 2),
            "ttft_ms_std": round(sample_std(ttft_list), 2),
            "throughput_tok_s_mean": round(sum(throughput_list) / len(throughput_list), 2),
            "throughput_tok_s_std": round(sample_std(throughput_list), 2),
            "perplexity_mean": round(ppl_mean, 4),
            "perplexity_std": round(ppl_std, 4),
            "ppl_num_segments": n_segs,
            "ppl_eval_window": used_window,
            "status": "OK",
        }

    except VramGuardError as e:
        print(f"\n[RUPTURE VRAM GUARD] {e}", flush=True)
        return make_oom_result(
            machine, tier_name, model_name, physical_vram_mb, memory_fraction,
            effective_vram_mb, weight_quant, kv_quant, kv_meta,
            use_flash_attention, attn_label, context_len,
            "OOM_VRAM_GUARD", ppl_eval_window,
        )

    except (torch.cuda.OutOfMemoryError, MemoryError, RuntimeError) as e:
        msg = str(e).lower()
        if "sysmem fallback" in msg:
            status = "OOM_SYSMEM_FALLBACK"
        elif "out of memory" in msg or "cuda error: out of memory" in msg:
            status = "OOM_CUDA"
        else:
            raise
        print(f"\n[RUPTURE MÉMOIRE : {status}] {e}", flush=True)
        return make_oom_result(
            machine, tier_name, model_name, physical_vram_mb, memory_fraction,
            effective_vram_mb, weight_quant, kv_quant, kv_meta,
            use_flash_attention, attn_label, context_len,
            status, ppl_eval_window,
        )

    finally:
        if model is not None:
            del model
        torch.cuda.empty_cache()


def save_result_to_csv(result: Dict[str, object], filepath: Path):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    file_exists = filepath.exists()
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=V3_CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(result)
    print(f"\n[CSV] Enregistré dans {filepath}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Banc d'essai V3 : interaction KV-Cache (HQQ) x FlashAttention",
    )
    parser.add_argument("--tier", choices=list(TIERS.keys()), required=True)
    parser.add_argument("--kv-quant", choices=["fp16", "int8", "int4", "int2"], required=True)
    parser.add_argument("--flash-attention", choices=["on", "off"], required=True)
    parser.add_argument("--context-len", type=int, required=True)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--wikitext-path", default=DEFAULT_WIKITEXT_PATH)
    parser.add_argument("--weight-quant", choices=["fp16", "int4", "int8"], default=None)
    parser.add_argument("--memory-fraction", type=float, default=None)
    parser.add_argument("--vram-guard", choices=["off", "auto", "strict"], default=None)
    parser.add_argument("--group-size", type=int, default=HQQ_GROUP_SIZE)
    parser.add_argument("--residual-length", type=int, default=HQQ_RESIDUAL_LENGTH)
    parser.add_argument("--ppl-segments", type=int, default=PPL_NUM_SEGMENTS)
    parser.add_argument("--ppl-eval-window", type=int, default=PPL_EVAL_WINDOW)
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--output-csv", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    use_flash = args.flash_attention == "on"
    out_csv = (
        Path(args.output_csv)
        if args.output_csv
        else RESULTS_DIR / f"results_v3_{args.tier}.csv"
    )

    print("=" * 78)
    print(
        f"BENCHMARK V3 | Palier={args.tier} | KV={args.kv_quant} (HQQ) | "
        f"Flash={use_flash} | Ctx={args.context_len}"
    )
    print(f"Sortie CSV : {out_csv}")
    print("=" * 78, flush=True)

    result = run_configuration(
        tier_name=args.tier,
        kv_quant=args.kv_quant,
        use_flash_attention=use_flash,
        context_len=args.context_len,
        model_path=args.model_path,
        wikitext_path=args.wikitext_path,
        weight_quant_override=args.weight_quant,
        memory_fraction_override=args.memory_fraction,
        vram_guard_mode=args.vram_guard,
        group_size=args.group_size,
        residual_length=args.residual_length,
        ppl_segments=args.ppl_segments,
        ppl_eval_window=args.ppl_eval_window,
        skip_ppl=args.skip_ppl,
    )
    print("\n--- Résultat V3 ---")
    print(json.dumps(result, indent=2))
    save_result_to_csv(result, out_csv)


if __name__ == "__main__":
    main()
