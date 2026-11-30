"""
v3_verify_ppl.py — Vérification d'équivalence en FP16 (passe directe vs pas à pas).

Répond directement au 7e point des retours de Dr. Yankam :
vérifier qu'en FP16 natif (DynamicCache), le calcul de perplexité autorégressif
pas à pas (avec cache KV) donne la même valeur qu'une passe directe unique
`model(input_ids)` sur exactement les mêmes tokens cibles.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v3_benchmark import (  # noqa: E402
    evaluate_segment_perplexity,
    load_model_and_tokenizer,
    load_wikitext_tokens,
    set_deterministic_seed,
    split_disjoint_segments,
)
from v3_config import DEFAULT_MODEL_PATH, DEFAULT_WIKITEXT_PATH, PPL_EVAL_WINDOW, PPL_INIT_LEN  # noqa: E402


def compute_direct_pass_perplexity(
    model,
    seg_ids: torch.Tensor,
    start_target_idx: int,
) -> float:
    """Calcule la perplexité par une seule passe directe sans boucle ni cache.

    Les logits en position `t` prédisent le token `t + 1`.
    Pour aligner exactement avec l'évaluation pas à pas débutant au token cible
    `start_target_idx`, on sélectionne logits[:, start_target_idx - 1 : -1, :]
    et cibles seg_ids[:, start_target_idx:].
    """
    if start_target_idx < 1 or start_target_idx >= seg_ids.size(1):
        raise ValueError(f"start_target_idx invalide : {start_target_idx}")

    input_gpu = seg_ids.to("cuda")
    with torch.no_grad():
        outputs = model(input_gpu, use_cache=False)
        shift_logits = outputs.logits[:, start_target_idx - 1 : -1, :].contiguous()
        shift_labels = input_gpu[:, start_target_idx:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="mean",
        )
    ppl = torch.exp(loss).item()
    torch.cuda.empty_cache()
    return float(ppl)


def verify_segment(
    model,
    seg_ids: torch.Tensor,
    eval_window: int,
    tol_rel: float = 1e-3,
) -> Dict[str, object]:
    """Compare passe directe et passe pas-à-pas en FP16 sur le même segment."""
    seq_len = seg_ids.size(1)
    if eval_window <= 0 or eval_window >= seq_len - PPL_INIT_LEN:
        prefix_len = min(PPL_INIT_LEN, max(1, seq_len // 4))
    else:
        prefix_len = seq_len - eval_window

    ppl_direct = compute_direct_pass_perplexity(model, seg_ids, start_target_idx=prefix_len)
    ppl_step = evaluate_segment_perplexity(
        model,
        seg_ids,
        kv_quant="fp16",
        eval_window=eval_window,
    )
    abs_diff = abs(ppl_direct - ppl_step)
    rel_diff = abs_diff / max(ppl_direct, 1e-12)
    return {
        "seq_len": seq_len,
        "start_target_idx": prefix_len,
        "evaluated_tokens": seq_len - prefix_len,
        "ppl_direct": round(ppl_direct, 6),
        "ppl_step_by_step": round(ppl_step, 6),
        "abs_diff": round(abs_diff, 6),
        "rel_diff": round(rel_diff, 6),
        "passed": rel_diff <= tol_rel,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Vérification FP16 : perplexité passe directe vs pas à pas",
    )
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--wikitext-path", default=DEFAULT_WIKITEXT_PATH)
    parser.add_argument("--context-lens", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--num-segments", type=int, default=3)
    parser.add_argument("--eval-window", type=int, default=0, help="0 = séquence complète après amorce")
    parser.add_argument("--tol-rel", type=float, default=1e-3)
    parser.add_argument("--flash-attention", choices=["on", "off"], default="off")
    parser.add_argument(
        "--output-json",
        default="results/v3_ppl_equivalence_report.json",
    )
    args = parser.parse_args(argv)

    set_deterministic_seed(42)
    model, tokenizer, attn_label = load_model_and_tokenizer(
        model_path=args.model_path,
        weight_quant="fp16",
        use_flash_attention=(args.flash_attention == "on"),
    )

    all_tokens = load_wikitext_tokens(tokenizer, args.wikitext_path)
    report: List[Dict[str, object]] = []
    all_passed = True

    for ctx in args.context_lens:
        segments = split_disjoint_segments(all_tokens, ctx, args.num_segments)
        for seg_idx, seg in enumerate(segments, 1):
            res = verify_segment(
                model,
                seg,
                eval_window=args.eval_window,
                tol_rel=args.tol_rel,
            )
            res["context_length"] = ctx
            res["segment_index"] = seg_idx
            res["attn_impl"] = attn_label
            report.append(res)
            if not res["passed"]:
                all_passed = False
            print(
                f"[Ctx={ctx} Seg={seg_idx}] Direct={res['ppl_direct']:.5f} | "
                f"Pas-à-pas={res['ppl_step_by_step']:.5f} | "
                f"Écart rel={res['rel_diff']:.2e} -> {'OK' if res['passed'] else 'ÉCHEC'}",
                flush=True,
            )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_path": args.model_path,
        "attn_impl": attn_label,
        "eval_window": args.eval_window,
        "tol_rel": args.tol_rel,
        "all_passed": all_passed,
        "checks": report,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nRapport enregistré : {out_path} (all_passed={all_passed})")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
