"""
03_quant_conjointe_v2.py (Version 2.1 - Scientifiquement Blindée)
Corrections majeures :
1. PPL : Correction de l'off-by-one causal (target = x_{i+1}).
2. PPL : Instanciation explicite de QuantizedCache passé via past_key_values.
3. PPL : Échantillon représentatif de 2048 tokens (amorce 64 tokens).
4. Cache : Support quanto (2, 4 bits) et hqq (8 bits, minuscules).
5. Système : Cooldown de 10 s anti-throttling et filtrage strict des exceptions OOM.
"""

import argparse
import time
import json
import csv
import os
import socket
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.generation.streamers import BaseStreamer
from transformers.cache_utils import QuantizedCache, DynamicCache

# ---------------------------------------------------------------------------
# Reproductibilité déterministe
# ---------------------------------------------------------------------------
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

MODEL_PATH = r"models\Meta-Llama-3-8B"
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
CSV_FILENAME = "results_v2_conjointe.csv"
MACHINE_NAME = socket.gethostname()  # Nom auto-detect de la machine (KAAYNOS / FRANCIS)

WARMUP_RUNS = 1           # 1 run d'amorçage
NUM_REPETITIONS = 5       # 5 répétitions pour la variance statistique
MAX_NEW_TOKENS = 128      # Tokens générés par run
EVAL_PPL_TOKENS = 2048    # Échantillon robuste pour la PPL autorégressive
COOLDOWN_SECONDS = 10     # Cooldown thermique pour stabiliser la fréquence GPU


# ---------------------------------------------------------------------------
# 1. Streamer synchrone (TTFT + Débit en 1 seul run)
# ---------------------------------------------------------------------------
class FirstTokenStreamer(BaseStreamer):
    def __init__(self):
        self.first_token_time = None
        self.is_prompt = True

    def put(self, value):
        if self.is_prompt:
            self.is_prompt = False
        elif self.first_token_time is None:
            torch.cuda.synchronize()
            self.first_token_time = time.perf_counter()

    def end(self):
        pass


# ---------------------------------------------------------------------------
# 2. Garde-fou VRAM robuste
# ---------------------------------------------------------------------------
def check_vram_safety(context_len: int, kv_quant: str):
    total_vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
    allocated_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    reserved_mb = torch.cuda.memory_reserved() / (1024 ** 2)
    active_memory_mb = max(allocated_mb, reserved_mb)

    seuil_ratio = 0.85 if total_vram_mb < 10000 else 0.98
    seuil_max_mb = total_vram_mb * seuil_ratio
    
    if kv_quant == "int2":
        ko_par_token = 0.015625
    elif kv_quant == "int4":
        ko_par_token = 0.03125
    elif kv_quant == "int8":
        ko_par_token = 0.0625
    else:
        ko_par_token = 0.125

    kv_estime_mb = (context_len + MAX_NEW_TOKENS) * ko_par_token
    vram_totale_estimee = active_memory_mb + kv_estime_mb
    
    print(f"[VRAM Guard] Mémoire active : {active_memory_mb:.1f} Mo (Alloc:{allocated_mb:.1f}, Reserv:{reserved_mb:.1f}) | Cache ({kv_quant}) estimé : {kv_estime_mb:.1f} Mo | Max sûr : {seuil_max_mb:.1f} Mo", flush=True)

    if active_memory_mb > seuil_max_mb or vram_totale_estimee > (total_vram_mb * 0.99):
        raise torch.cuda.OutOfMemoryError(
            f"[VRAM Guard ALERTE] Dépassement physique détecté ({vram_totale_estimee:.1f} Mo > {total_vram_mb:.1f} Mo max)."
        )


# ---------------------------------------------------------------------------
# 3. Gestion des caches quantifiés (generate et forward explicite)
# ---------------------------------------------------------------------------
def get_cache_config_dict(kv_quant: str):
    """Retourne la configuration pour model.generate()"""
    if kv_quant == "fp16":
        return {}
    elif kv_quant == "int8":
        return {"cache_implementation": "quantized", "cache_config": {"backend": "hqq", "nbits": 8}}
    elif kv_quant == "int4":
        return {"cache_implementation": "quantized", "cache_config": {"backend": "quanto", "nbits": 4}}
    elif kv_quant == "int2":
        return {"cache_implementation": "quantized", "cache_config": {"backend": "quanto", "nbits": 2}}
    else:
        raise ValueError(f"Format de cache inconnu : {kv_quant}")


def create_explicit_cache_object(kv_quant: str, model):
    """Instanciation explicite du Cache pour model.forward() (compatible transformers v5.18 & v5.19)"""
    if kv_quant == "fp16":
        return DynamicCache()
    elif kv_quant == "int8":
        return QuantizedCache(backend="hqq", config=model.config, nbits=8, axis_key=1, axis_value=1)
    elif kv_quant == "int4":
        return QuantizedCache(backend="quanto", config=model.config, nbits=4)
    elif kv_quant == "int2":
        return QuantizedCache(backend="quanto", config=model.config, nbits=2)
    else:
        raise ValueError(f"Format de cache inconnu : {kv_quant}")


# ---------------------------------------------------------------------------
# 4. Chargement du modèle
# ---------------------------------------------------------------------------
def load_model(weight_quant: str, use_flash_attention: bool):
    print(f"\n[load_model] Poids : {weight_quant} | FlashAttention : {use_flash_attention}...", flush=True)

    try:
        import flash_attn
        has_flash_package = True
    except ImportError:
        has_flash_package = False

    if use_flash_attention:
        if has_flash_package:
            attn_implementation = "flash_attention_2"
        else:
            attn_implementation = "sdpa"
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(False)
    else:
        attn_implementation = "sdpa"
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    try:
        if weight_quant == "int8":
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_PATH,
                dtype=torch.float16,
                quantization_config=bnb_config,
                device_map="cuda",
                attn_implementation=attn_implementation,
            )
        elif weight_quant == "int4":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_PATH,
                dtype=torch.float16,
                quantization_config=bnb_config,
                device_map="cuda",
                attn_implementation=attn_implementation,
            )
        else:
            raise ValueError(f"Quantization des poids inconnue : {weight_quant}")
    except (torch.cuda.OutOfMemoryError, MemoryError) as e:
        raise torch.cuda.OutOfMemoryError(f"[OOM au Chargement] Impossible de charger les poids {weight_quant} : {e}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.generation_config.max_length = None
    model.eval()
    return model, tokenizer


def build_prompt(context_len: int, tokenizer):
    base_text = (
        "The quick brown fox jumps over the lazy dog. "
        "Large language models require significant memory resources. "
    )
    text = base_text
    while len(tokenizer.encode(text)) < context_len:
        text += base_text
    input_ids = tokenizer.encode(text, return_tensors="pt")[:, :context_len].to("cuda")
    return input_ids


# ---------------------------------------------------------------------------
# 5. Mesure synchrone de génération
# ---------------------------------------------------------------------------
def measure_single_run(model, tokenizer, context_len: int, kv_quant: str):
    input_ids = build_prompt(context_len, tokenizer)
    streamer = FirstTokenStreamer()
    cache_kwargs = get_cache_config_dict(kv_quant)

    generate_kwargs = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
        "return_dict_in_generate": True,
        "output_scores": False,
        "streamer": streamer,
        **cache_kwargs
    }

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    with torch.no_grad():
        outputs = model.generate(input_ids, **generate_kwargs)

    torch.cuda.synchronize()
    t_end = time.perf_counter()

    t_first = streamer.first_token_time
    ttft_ms = (t_first - t_start) * 1000 if t_first else (t_end - t_start) * 1000

    num_generated = outputs.sequences.shape[1] - input_ids.shape[1]
    t_decoding = t_end - t_first if t_first else (t_end - t_start)
    throughput = (num_generated - 1) / t_decoding if (t_decoding > 0 and num_generated > 1) else 0.0

    return ttft_ms, throughput


# ---------------------------------------------------------------------------
# 6. Perplexité autorégressive pas-à-pas évaluant le KV-Cache quantifié
# ---------------------------------------------------------------------------
def compute_cache_aware_perplexity(model, tokenizer, kv_quant: str, wikitext_path: str = "data/wikitext2.txt", eval_len: int = EVAL_PPL_TOKENS):
    if os.path.exists(wikitext_path):
        with open(wikitext_path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        text = "Artificial intelligence requires efficient memory management for long contexts. " * 300

    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids[:, :eval_len].to("cuda")
    actual_len = input_ids.size(1)

    # 1. Instanciation explicite du cache quantifié
    cache = create_explicit_cache_object(kv_quant, model)
    print(f"[compute_perplexity] Type d'objet Cache instancié : {type(cache).__name__} ({kv_quant}) sur {actual_len} tokens...", flush=True)

    nlls = []
    init_len = 64  # Amorce initiale pour peupler le cache

    with torch.no_grad():
        # Passe initiale d'amorce
        init_inputs = input_ids[:, :init_len]
        outputs = model(init_inputs, use_cache=True, past_key_values=cache)
        past = outputs.past_key_values

        # Premier token suivant : les logits en -1 prédisent le token à l'index init_len
        target_first = input_ids[:, init_len]
        loss_first = F.cross_entropy(outputs.logits[:, -1, :], target_first)
        nlls.append(loss_first)

        # Boucle autorégressive : les logits pour le token i prédisent le token i + 1
        for i in range(init_len, actual_len - 1):
            token_in = input_ids[:, i:i+1]
            target_token = input_ids[:, i+1]  # <--- OFF-BY-ONE CORRIGÉ

            out = model(token_in, use_cache=True, past_key_values=past)
            loss = F.cross_entropy(out.logits[:, -1, :], target_token)
            nlls.append(loss)
            past = out.past_key_values

            if (i - init_len + 1) % 500 == 0:
                print(f"  [PPL Progression] {i - init_len + 1}/{actual_len - init_len} tokens évalués...", flush=True)

    ppl = torch.exp(torch.stack(nlls).mean())
    print(f"  [Perplexité Réelle Cache] PPL = {ppl.item():.3f}", flush=True)
    return ppl.item(), actual_len


# ---------------------------------------------------------------------------
# 7. Boucle d'expérience avec repos thermique
# ---------------------------------------------------------------------------
def run_configuration(weight_quant: str, kv_quant: str, use_flash_attention: bool, context_len: int):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = None
    try:
        model, tokenizer = load_model(weight_quant, use_flash_attention)
        check_vram_safety(context_len, kv_quant)

        torch.cuda.reset_peak_memory_stats()

        # Warm-up
        print(f"[run_configuration] Warm-up ({WARMUP_RUNS} run)...", flush=True)
        for _ in range(WARMUP_RUNS):
            measure_single_run(model, tokenizer, context_len, kv_quant)

        # Cooldown thermique pré-mesure
        time.sleep(COOLDOWN_SECONDS)

        # Répétitions officielles
        print(f"[run_configuration] Mesure ({NUM_REPETITIONS} répétitions)...", flush=True)
        ttft_list, throughput_list = [], []
        for rep in range(NUM_REPETITIONS):
            ttft, throughput = measure_single_run(model, tokenizer, context_len, kv_quant)
            ttft_list.append(ttft)
            throughput_list.append(throughput)
            print(f"  Répétition {rep+1}/{NUM_REPETITIONS} : TTFT={ttft:.1f}ms, débit={throughput:.1f} tok/s", flush=True)
            
            # Cooldown thermique inter-passes
            torch.cuda.synchronize()
            time.sleep(COOLDOWN_SECONDS)

        vram_inference_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        # Mesure de la perplexité autorégressive avec le cache quantifié
        torch.cuda.empty_cache()
        perplexity, eval_tokens = compute_cache_aware_perplexity(model, tokenizer, kv_quant)

        result = {
            "machine": MACHINE_NAME,
            "weight_quantization": weight_quant,
            "kv_quantization": kv_quant,
            "flash_attention": use_flash_attention,
            "context_length": context_len,
            "eval_tokens": eval_tokens,
            "vram_inference_mb": round(vram_inference_mb, 1),
            "ttft_ms_mean": round(sum(ttft_list) / len(ttft_list), 2),
            "ttft_ms_std": round(_std(ttft_list), 2),
            "throughput_tok_s_mean": round(sum(throughput_list) / len(throughput_list), 2),
            "throughput_tok_s_std": round(_std(throughput_list), 2),
            "perplexity": round(perplexity, 3),
        }

    except (torch.cuda.OutOfMemoryError, MemoryError, RuntimeError) as e:
        error_msg = str(e)
        # Filtrage STRICT : seules les vraies saturations de VRAM sont interceptées
        if any(k in error_msg.lower() for k in ["out of memory", "vram guard"]):
            print(f"\n[RUPTURE MATÉRIELLE] {error_msg}", flush=True)
            result = {
                "machine": MACHINE_NAME,
                "weight_quantization": weight_quant,
                "kv_quantization": kv_quant,
                "flash_attention": use_flash_attention,
                "context_length": context_len,
                "eval_tokens": EVAL_PPL_TOKENS,
                "vram_inference_mb": "OOM",
                "ttft_ms_mean": "OOM",
                "ttft_ms_std": "OOM",
                "throughput_tok_s_mean": "OOM",
                "throughput_tok_s_std": "OOM",
                "perplexity": "OOM",
            }
        else:
            raise e

    finally:
        if model is not None:
            del model
        torch.cuda.empty_cache()

    return result


def _std(values):
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return variance ** 0.5


def save_result_to_csv(result: dict, filename: str = CSV_FILENAME):
    filepath = RESULTS_DIR / filename
    file_exists = filepath.exists()
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(result.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(result)
    print(f"\n[save_result_to_csv] Enregistré dans {filepath}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Script 3 V2.1 : Étude conjointe rigoureuse Poids x Cache")
    parser.add_argument("--quant", choices=["int8", "int4"], default="int4")
    parser.add_argument("--kv-quant", choices=["fp16", "int8", "int4", "int2"], default="int4")
    parser.add_argument("--flash-attention", choices=["on", "off"], default="off")
    parser.add_argument("--context-len", type=int, default=512)
    args = parser.parse_args()

    use_flash = args.flash_attention == "on"
    print("=" * 75)
    print(f"OFFICIEL CONJOINTE : Poids={args.quant} | Cache={args.kv_quant} | Flash={use_flash} | Ctx={args.context_len}")
    print(f"Fichier de sortie : results/{CSV_FILENAME}")
    print("=" * 75, flush=True)

    result = run_configuration(args.quant, args.kv_quant, use_flash, args.context_len)
    print("\n--- Résultat Final ---")
    print(json.dumps(result, indent=2))
    save_result_to_csv(result)


if __name__ == "__main__":
    main()
