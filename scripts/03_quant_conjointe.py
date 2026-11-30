"""
03_quant_conjointe.py
Phase 3 : Etude conjointe finale (Poids quantifies x KV-Cache quantifie x FlashAttention).
Grille elaguee : Poids (INT4, INT8) x Cache (INT4, INT8).
Enregistre automatiquement dans results/results_conjointe.csv.
"""

import argparse
import time
import json
import csv
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ---------------------------------------------------------------------------
# Configuration generale
# ---------------------------------------------------------------------------

MODEL_PATH = r"models\Meta-Llama-3-8B"
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
CSV_FILENAME = "results_conjointe.csv" # Fichier automatique dedie

WARMUP_RUNS = 2           # runs jetes avant mesure
NUM_REPETITIONS = 5       # repetitions par configuration
MAX_NEW_TOKENS = 128      # tokens generes par run de mesure
EVAL_TOKENS_COUNT = 20480 # taille de l'echantillon WikiText-2


# ---------------------------------------------------------------------------
# 1. Garde-fou VRAM adaptatif pour la compression conjointe
# ---------------------------------------------------------------------------

def check_vram_safety(context_len: int, kv_quant: str):
    """
    Verifie l'admissibilite physique avec double compression (Poids + Cache).
    INT8 cache = 64 Ko/token  (0.0625 Mo)
    INT4 cache = 32 Ko/token  (0.03125 Mo)
    """
    total_vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
    allocated_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    seuil_max_mb = total_vram_mb * 0.85
    
    ko_par_token = 0.03125 if kv_quant == "int4" else 0.0625
    kv_estime_mb = (context_len + MAX_NEW_TOKENS) * ko_par_token
    vram_totale_estimee_mb = allocated_mb + kv_estime_mb
    
    print(f"[VRAM Guard] Poids charges : {allocated_mb:.1f} Mo | Cache ({kv_quant}) estime : {kv_estime_mb:.1f} Mo | Pic prevu : {vram_totale_estimee_mb:.1f} Mo (Limite sûre : {seuil_max_mb:.1f} Mo)", flush=True)

    if allocated_mb > seuil_max_mb or vram_totale_estimee_mb > (total_vram_mb * 0.95):
        raise torch.cuda.OutOfMemoryError(
            f"[VRAM Guard ALERTE] Depassement physique ({vram_totale_estimee_mb:.1f} Mo > {total_vram_mb:.1f} Mo max). "
            f"Arret immediat pour proteger le GPU !"
        )


# ---------------------------------------------------------------------------
# 2. Chargement du modele (Poids quantifies INT4 ou INT8)
# ---------------------------------------------------------------------------

def load_model(weight_quant: str, use_flash_attention: bool):
    print(f"\n[load_model] Chargement des poids : {weight_quant} | FlashAttention={use_flash_attention}...", flush=True)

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
            torch.backends.cuda.enable_math_sdp(False)
    else:
        attn_implementation = "sdpa"
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    if weight_quant == "int8":
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float16,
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
            torch_dtype=torch.float16,
            quantization_config=bnb_config,
            device_map="cuda",
            attn_implementation=attn_implementation,
        )
    else:
        raise ValueError(f"Quantization des poids inconnue pour l'etude conjointe : {weight_quant}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.generation_config.max_length = None
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# 3. Mesures (Double compression a la generation)
# ---------------------------------------------------------------------------

def measure_vram():
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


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


def configure_cache_args(kv_quant: str):
    nbits = 4 if kv_quant == "int4" else 8
    return {
        "cache_implementation": "quantized",
        "cache_config": {"backend": "quanto", "nbits": nbits}
    }


def measure_ttft_and_throughput(model, tokenizer, context_len: int, kv_quant: str):
    input_ids = build_prompt(context_len, tokenizer)
    cache_args = configure_cache_args(kv_quant)

    generate_kwargs = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
        "return_dict_in_generate": True,
        "output_scores": False,
        **cache_args
    }

    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.no_grad():
        outputs = model.generate(input_ids, **generate_kwargs)

    torch.cuda.synchronize()
    end = time.perf_counter()

    total_time = end - start
    num_generated = outputs.sequences.shape[1] - input_ids.shape[1]

    ttft_ms = measure_ttft_isolated(model, tokenizer, input_ids, cache_args)
    throughput = num_generated / total_time if total_time > 0 else 0.0
    return ttft_ms, throughput


def measure_ttft_isolated(model, tokenizer, input_ids, cache_args):
    generate_kwargs = {
        "max_new_tokens": 1,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
        **cache_args
    }
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        model.generate(input_ids, **generate_kwargs)
    torch.cuda.synchronize()
    end = time.perf_counter()
    return (end - start) * 1000


def compute_perplexity(model, tokenizer, wikitext_subset_path: str = "data/wikitext2.txt"):
    if wikitext_subset_path and os.path.exists(wikitext_subset_path):
        with open(wikitext_subset_path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        text = "Artificial intelligence requires efficient memory management for long contexts. " * 300

    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids[:, :EVAL_TOKENS_COUNT].to("cuda")
    seq_len = input_ids.size(1)

    max_length = 1024
    stride = 512
    nlls = []
    total_chunks = (seq_len - 1) // stride + 1

    print(f"[compute_perplexity] Evaluation sur {seq_len} tokens ({total_chunks} blocs)...", flush=True)

    for chunk_idx, i in enumerate(range(0, seq_len, stride), 1):
        begin_loc = max(i + stride - max_length, 0)
        end_loc = min(i + stride, seq_len)
        trg_len = end_loc - i
        input_chunk = input_ids[:, begin_loc:end_loc]
        target_chunk = input_chunk.clone()
        target_chunk[:, :-trg_len] = -100

        with torch.no_grad():
            outputs = model(input_chunk, labels=target_chunk)
            neg_log_likelihood = outputs.loss

        nlls.append(neg_log_likelihood)
        if chunk_idx % 10 == 0 or chunk_idx == total_chunks:
            print(f"  [Perplexite] Progression : {chunk_idx}/{total_chunks} blocs traites...", flush=True)

    ppl = torch.exp(torch.stack(nlls).mean())
    print(f"  [Perplexite] Terminee ! PPL = {ppl.item():.2f}", flush=True)
    return ppl.item()


# ---------------------------------------------------------------------------
# 4. Boucle d'experience securisee
# ---------------------------------------------------------------------------

def run_configuration(weight_quant: str, kv_quant: str, use_flash_attention: bool, context_len: int):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = None
    try:
        model, tokenizer = load_model(weight_quant, use_flash_attention)
        check_vram_safety(context_len, kv_quant)

        print(f"[run_configuration] Warm-up ({WARMUP_RUNS} runs)...", flush=True)
        for _ in range(WARMUP_RUNS):
            measure_ttft_and_throughput(model, tokenizer, context_len, kv_quant)

        print(f"[run_configuration] Mesure ({NUM_REPETITIONS} repetitions)...", flush=True)
        ttft_list, throughput_list = [], []
        for rep in range(NUM_REPETITIONS):
            ttft, throughput = measure_ttft_and_throughput(model, tokenizer, context_len, kv_quant)
            ttft_list.append(ttft)
            throughput_list.append(throughput)
            print(f"  Repetition {rep+1}/{NUM_REPETITIONS} : TTFT={ttft:.1f}ms, debit={throughput:.1f} tok/s", flush=True)

        vram_mb = measure_vram()
        perplexity = compute_perplexity(model, tokenizer, "data/wikitext2.txt")

        result = {
            "weight_quantization": weight_quant,
            "kv_quantization": kv_quant,
            "flash_attention": use_flash_attention,
            "context_length": context_len,
            "eval_tokens": EVAL_TOKENS_COUNT,
            "vram_mb": round(vram_mb, 1),
            "ttft_ms_mean": round(sum(ttft_list) / len(ttft_list), 2),
            "ttft_ms_std": round(_std(ttft_list), 2),
            "throughput_tok_s_mean": round(sum(throughput_list) / len(throughput_list), 2),
            "throughput_tok_s_std": round(_std(throughput_list), 2),
            "perplexity": round(perplexity, 3),
        }

    except (torch.cuda.OutOfMemoryError, MemoryError, RuntimeError) as e:
        error_msg = str(e)
        if "out of memory" in error_msg.lower() or "VRAM Guard" in error_msg or "cuda error" in error_msg.lower():
            print(f"\n[RUPTURE MATERIELLE] {error_msg}", flush=True)
            result = {
                "weight_quantization": weight_quant,
                "kv_quantization": kv_quant,
                "flash_attention": use_flash_attention,
                "context_length": context_len,
                "eval_tokens": EVAL_TOKENS_COUNT,
                "vram_mb": "OOM",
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

    print(f"\n[save_result_to_csv] Resultat enregistre dans {filepath}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Script 3 : Etude conjointe Poids x Cache quantifies")
    parser.add_argument("--quant", choices=["int8", "int4"], default="int4", help="Quantization des POIDS (INT8 ou INT4)")
    parser.add_argument("--kv-quant", choices=["int8", "int4"], default="int4", help="Quantization du KV-CACHE (INT8 ou INT4)")
    parser.add_argument("--flash-attention", choices=["on", "off"], default="off")
    parser.add_argument("--context-len", type=int, default=512)
    args = parser.parse_args()

    use_flash = args.flash_attention == "on"

    print("=" * 75)
    print(f"ETUDE CONJOINTE : Poids={args.quant} | KV-Cache={args.kv_quant} | Flash={use_flash} | Ctx={args.context_len}")
    print(f"Fichier automatique : results/{CSV_FILENAME}")
    print("=" * 75, flush=True)

    result = run_configuration(args.quant, args.kv_quant, use_flash, args.context_len)

    print("\n--- Resultat Final ---")
    print(json.dumps(result, indent=2))

    save_result_to_csv(result)


if __name__ == "__main__":
    main()
