"""
01_quant_poids.py (Version 2.2 - Harmonisee)
Baseline officielle : Quantification des POIDS SEULS (Cache fixe en FP16 natif).
Protocole 100% harmonise avec les scripts 02 et 03 :
1. Meme calcul de perplexite autoregressive pas-a-pas avec DynamicCache (2048 tokens).
2. Meme streamer synchrone FirstTokenStreamer (TTFT et debit en 1 seul passage).
3. Meme cooldown thermique de 10 s entre les repetitions.
4. Vrai mode sans Flash (Flash ET Memory-Efficient desactives).
5. Garde-fou VRAM robuste (Allocated + Reserved).
Enregistre automatiquement dans results/results_v2_poids.csv.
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
from transformers.cache_utils import DynamicCache

# ---------------------------------------------------------------------------
# Reproductibilite deterministe
# ---------------------------------------------------------------------------
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

MODEL_PATH = r"models\Meta-Llama-3-8B"
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
CSV_FILENAME = "results_v2_poids.csv" # Fichier officiel des poids
MACHINE_NAME = socket.gethostname()  # Nom auto-detect de la machine (KAAYNOS / FRANCIS)

WARMUP_RUNS = 1           # 1 run d'amorcage
NUM_REPETITIONS = 5       # 5 repetitions pour variance statistique
MAX_NEW_TOKENS = 128      # Tokens generes par run
EVAL_PPL_TOKENS = 2048    # Echantillon fixe WikiText-2 harmonise
COOLDOWN_SECONDS = 10     # Cooldown thermique inter-passes


# ---------------------------------------------------------------------------
# 1. Streamer synchrone (TTFT + Debit en 1 seul passage)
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
# 2. Garde-fou VRAM robuste (Allocated + Reserved)
# ---------------------------------------------------------------------------
def check_vram_safety(context_len: int):
    total_vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
    allocated_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    reserved_mb = torch.cuda.memory_reserved() / (1024 ** 2)
    active_memory_mb = max(allocated_mb, reserved_mb)

    # 98% sur station 16 Go, 85% sur PC portable 8 Go
    seuil_ratio = 0.85 if total_vram_mb < 10000 else 0.98
    seuil_max_mb = total_vram_mb * seuil_ratio
    
    # Cache FP16 natif fixe = 128 Ko par token (0.125 Mo)
    kv_estime_mb = (context_len + MAX_NEW_TOKENS) * 0.125
    vram_totale_estimee = active_memory_mb + kv_estime_mb
    
    print(f"[VRAM Guard] Memoire active : {active_memory_mb:.1f} Mo (Alloc:{allocated_mb:.1f}, Reserv:{reserved_mb:.1f}) | Cache FP16 estime : {kv_estime_mb:.1f} Mo | Max sûr : {seuil_max_mb:.1f} Mo", flush=True)

    if active_memory_mb > seuil_max_mb or vram_totale_estimee > (total_vram_mb * 0.99):
        raise torch.cuda.OutOfMemoryError(
            f"[VRAM Guard ALERTE] Depassement physique detecte ({vram_totale_estimee:.1f} Mo > {total_vram_mb:.1f} Mo max)."
        )


# ---------------------------------------------------------------------------
# 3. Chargement du modele (Poids variables, Vrai mode sans Flash)
# ---------------------------------------------------------------------------
def load_model(quant: str, use_flash_attention: bool):
    print(f"\n[load_model] Poids : {quant} | FlashAttention : {use_flash_attention}...", flush=True)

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
        # Vrai mode sans Flash : on coupe Flash ET Memory-Efficient
        attn_implementation = "sdpa"
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    try:
        if quant == "fp16":
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_PATH,
                dtype=torch.float16,
                device_map="cuda",
                attn_implementation=attn_implementation,
            )
        elif quant == "int8":
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_PATH,
                dtype=torch.float16,
                quantization_config=bnb_config,
                device_map="cuda",
                attn_implementation=attn_implementation,
            )
        elif quant == "int4":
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
            raise ValueError(f"Quantization des poids inconnue : {quant}")
    except (torch.cuda.OutOfMemoryError, MemoryError) as e:
        raise torch.cuda.OutOfMemoryError(f"[OOM au Chargement] Impossible de charger les poids {quant} : {e}")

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
# 4. Mesure synchrone de generation
# ---------------------------------------------------------------------------
def measure_single_run(model, tokenizer, context_len: int):
    input_ids = build_prompt(context_len, tokenizer)
    streamer = FirstTokenStreamer()

    generate_kwargs = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
        "return_dict_in_generate": True,
        "output_scores": False,
        "streamer": streamer,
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
# 5. Perplexite autoregressive pas-a-pas avec DynamicCache (Harmonisee)
# ---------------------------------------------------------------------------
def compute_cache_aware_perplexity(model, tokenizer, wikitext_path: str = "data/wikitext2.txt", eval_len: int = EVAL_PPL_TOKENS):
    if os.path.exists(wikitext_path):
        with open(wikitext_path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        text = "Artificial intelligence requires efficient memory management for long contexts. " * 300

    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids[:, :eval_len].to("cuda")
    actual_len = input_ids.size(1)

    # DynamicCache explicite en FP16 natif pour le script des poids
    cache = DynamicCache()
    print(f"[compute_perplexity] Cache instancie : DynamicCache (FP16 natif) sur {actual_len} tokens...", flush=True)

    nlls = []
    init_len = 64

    with torch.no_grad():
        init_inputs = input_ids[:, :init_len]
        outputs = model(init_inputs, use_cache=True, past_key_values=cache)
        past = outputs.past_key_values

        target_first = input_ids[:, init_len]
        loss_first = F.cross_entropy(outputs.logits[:, -1, :], target_first)
        nlls.append(loss_first)

        for i in range(init_len, actual_len - 1):
            token_in = input_ids[:, i:i+1]
            target_token = input_ids[:, i+1]

            out = model(token_in, use_cache=True, past_key_values=past)
            loss = F.cross_entropy(out.logits[:, -1, :], target_token)
            nlls.append(loss)
            past = out.past_key_values

            if (i - init_len + 1) % 500 == 0:
                print(f"  [PPL Progression] {i - init_len + 1}/{actual_len - init_len} tokens evalues...", flush=True)

    ppl = torch.exp(torch.stack(nlls).mean())
    print(f"  [Perplexite Harmonisee] PPL = {ppl.item():.3f}", flush=True)
    return ppl.item(), actual_len


# ---------------------------------------------------------------------------
# 6. Boucle principale avec refroidissement
# ---------------------------------------------------------------------------
def run_configuration(quant: str, use_flash_attention: bool, context_len: int):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = None
    try:
        model, tokenizer = load_model(quant, use_flash_attention)
        check_vram_safety(context_len)

        torch.cuda.reset_peak_memory_stats()

        # Warm-up
        print(f"[run_configuration] Warm-up ({WARMUP_RUNS} run)...", flush=True)
        for _ in range(WARMUP_RUNS):
            measure_single_run(model, tokenizer, context_len)

        # Pause thermique pre-mesure
        time.sleep(COOLDOWN_SECONDS)

        # Mesures officielles
        print(f"[run_configuration] Mesure ({NUM_REPETITIONS} repetitions)...", flush=True)
        ttft_list, throughput_list = [], []
        for rep in range(NUM_REPETITIONS):
            ttft, throughput = measure_single_run(model, tokenizer, context_len)
            ttft_list.append(ttft)
            throughput_list.append(throughput)
            print(f"  Repetition {rep+1}/{NUM_REPETITIONS} : TTFT={ttft:.1f}ms, debit={throughput:.1f} tok/s", flush=True)
            
            # Cooldown thermique inter-passes
            torch.cuda.synchronize()
            time.sleep(COOLDOWN_SECONDS)

        vram_inference_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        # Evaluation propre de la perplexite avec le cache
        torch.cuda.empty_cache()
        perplexity, eval_tokens = compute_cache_aware_perplexity(model, tokenizer)

        result = {
            "machine": MACHINE_NAME,
            "weight_quantization": quant,
            "kv_quantization": "fp16",  # Fixe en FP16 natif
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
        if any(k in error_msg.lower() for k in ["out of memory", "vram guard"]):
            print(f"\n[RUPTURE MATERIELLE] {error_msg}", flush=True)
            result = {
                "machine": MACHINE_NAME,
                "weight_quantization": quant,
                "kv_quantization": "fp16",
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
    print(f"\n[save_result_to_csv] Enregistre avec succes dans {filepath}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Script 1 V2.2 : Baseline officielle des POIDS seuls (Harmonisee)")
    parser.add_argument("--quant", choices=["fp16", "int8", "int4"], default="int4")
    parser.add_argument("--flash-attention", choices=["on", "off"], default="off")
    parser.add_argument("--context-len", type=int, default=512)
    args = parser.parse_args()

    use_flash = args.flash_attention == "on"
    print("=" * 75)
    print(f"OFFICIEL V2 POIDS : Poids={args.quant} | KV=fp16 | Flash={use_flash} | Ctx={args.context_len}")
    print(f"Fichier de sortie : results/{CSV_FILENAME}")
    print("=" * 75, flush=True)

    result = run_configuration(args.quant, use_flash, args.context_len)
    print("\n--- Resultat Final ---")
    print(json.dumps(result, indent=2))
    save_result_to_csv(result)


if __name__ == "__main__":
    main()
