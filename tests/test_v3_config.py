"""
tests/test_v3_config.py — Tests unitaires pour v3_config.py

Ces tests tournent sans GPU et sans modèle : ils vérifient la logique
pure des fonctions utilitaires (calcul VRAM, écart-type, cohérence des tiers).
Lance avec : python -m pytest tests/ -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import pytest

from v3_config import (
    CONTEXT_LENGTHS,
    HQQ_RESIDUAL_LENGTH,
    KV_LEVELS,
    TIERS,
    VALIDATION_CONTEXT_LENGTHS,
    estimate_kv_cache_mb,
    sample_std,
)


# ---------------------------------------------------------------------------
# estimate_kv_cache_mb
# ---------------------------------------------------------------------------

class TestEstimateKvCacheMb:
    """Vérifie la loi d'échelle mémoire du KV-cache."""

    def test_fp16_linear(self):
        """FP16 : empreinte exactement proportionnelle à la longueur."""
        mb_512 = estimate_kv_cache_mb(512, "fp16")
        mb_1024 = estimate_kv_cache_mb(1024, "fp16")
        assert pytest.approx(mb_1024 / mb_512, rel=1e-6) == 2.0

    def test_fp16_reference(self):
        """FP16 : 512 tokens = 512 × 0,125 Mo = 64,0 Mo."""
        assert pytest.approx(estimate_kv_cache_mb(512, "fp16"), rel=1e-6) == 64.0

    def test_int8_half_of_fp16_beyond_residual(self):
        """INT8 (HQQ) : tokens hors résidu comptent 0,5× FP16."""
        # Avec residual_length=128, 512 tokens -> 128 FP16 + 384 INT8
        mb = estimate_kv_cache_mb(512, "int8", residual_length=128)
        expected = 128 * 0.125 + 384 * 0.125 * 0.5
        assert pytest.approx(mb, rel=1e-6) == expected

    def test_int4_quarter_of_fp16_beyond_residual(self):
        """INT4 (HQQ) : tokens hors résidu comptent 0,25× FP16."""
        mb = estimate_kv_cache_mb(512, "int4", residual_length=128)
        expected = 128 * 0.125 + 384 * 0.125 * 0.25
        assert pytest.approx(mb, rel=1e-6) == expected

    def test_int2_eighth_of_fp16_beyond_residual(self):
        """INT2 (HQQ) : tokens hors résidu comptent 0,125× FP16."""
        mb = estimate_kv_cache_mb(512, "int2", residual_length=128)
        expected = 128 * 0.125 + 384 * 0.125 * 0.125
        assert pytest.approx(mb, rel=1e-6) == expected

    def test_int8_larger_than_int4(self):
        """INT8 doit consommer plus que INT4 pour la même longueur."""
        assert estimate_kv_cache_mb(1024, "int8") > estimate_kv_cache_mb(1024, "int4")

    def test_int4_larger_than_int2(self):
        """INT4 doit consommer plus que INT2."""
        assert estimate_kv_cache_mb(1024, "int4") > estimate_kv_cache_mb(1024, "int2")

    def test_quant_smaller_than_fp16(self):
        """Tout niveau quantifié doit être inférieur à FP16."""
        for kv in ["int8", "int4", "int2"]:
            assert estimate_kv_cache_mb(2048, kv) < estimate_kv_cache_mb(2048, "fp16"), kv

    def test_all_levels_covered(self):
        """Tous les niveaux KV_LEVELS doivent être calculables."""
        for kv in KV_LEVELS:
            mb = estimate_kv_cache_mb(1024, kv)
            assert mb > 0, f"Niveau {kv} retourne une valeur nulle ou négative"

    def test_unknown_kv_raises(self):
        """Un niveau inconnu lève ValueError."""
        with pytest.raises(ValueError, match="Format de KV-cache inconnu"):
            estimate_kv_cache_mb(512, "int16")

    def test_residual_clamp_when_longer_than_sequence(self):
        """Si residual_length >= seq_len, l'intégralité est en FP16 (aucune compression)."""
        mb_quant = estimate_kv_cache_mb(64, "int4", residual_length=1000)
        mb_fp16 = estimate_kv_cache_mb(64, "fp16")
        assert pytest.approx(mb_quant, rel=1e-6) == mb_fp16

    def test_monotonic_with_context_length(self):
        """L'empreinte croît strictement avec la longueur de contexte."""
        lengths = [512, 1024, 2048, 4096]
        for kv in KV_LEVELS:
            mbs = [estimate_kv_cache_mb(l, kv) for l in lengths]
            for i in range(len(mbs) - 1):
                assert mbs[i] < mbs[i + 1], f"{kv}: non-monotone à {lengths[i]}/{lengths[i+1]}"


# ---------------------------------------------------------------------------
# sample_std
# ---------------------------------------------------------------------------

class TestSampleStd:
    """Vérifie le calcul d'écart-type échantillonnal (Bessel, N-1)."""

    def test_known_values(self):
        """σ échantillonnal (N-1) de [2, 4, 4, 4, 5, 5, 7, 9].

        Moyenne = 5.0, variance Bessel = sum((x-5)^2) / 7 = 32/7,
        σ = sqrt(32/7) ≈ 2.1381.
        """
        import math
        values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
        expected = math.sqrt(32 / 7)
        assert pytest.approx(sample_std(values), rel=1e-6) == pytest.approx(expected, rel=1e-6)

    def test_constant_sequence(self):
        """Série constante -> écart-type nul."""
        assert sample_std([3.0, 3.0, 3.0]) == pytest.approx(0.0)

    def test_two_elements(self):
        """Avec deux éléments, écart-type = abs(a-b)/sqrt(2-1) = |a-b|."""
        assert sample_std([0.0, 2.0]) == pytest.approx(2.0 ** 0.5, rel=1e-6)

    def test_single_element_returns_zero(self):
        """Un seul élément : renvoie 0.0 (Bessel non applicable)."""
        assert sample_std([5.0]) == 0.0

    def test_empty_returns_zero(self):
        """Liste vide : renvoie 0.0."""
        assert sample_std([]) == 0.0


# ---------------------------------------------------------------------------
# TIERS & grille de contextes
# ---------------------------------------------------------------------------

class TestTiers:
    """Vérifie la cohérence des spécifications de paliers."""

    def test_all_tiers_present(self):
        assert set(TIERS.keys()) == {"16gb", "8gb_sim", "8gb_real"}

    def test_16gb_uses_fp16(self):
        assert TIERS["16gb"].weight_quant == "fp16"
        assert TIERS["16gb"].memory_fraction == pytest.approx(1.0)

    def test_8gb_sim_uses_int4_half_fraction(self):
        assert TIERS["8gb_sim"].weight_quant == "int4"
        assert TIERS["8gb_sim"].memory_fraction == pytest.approx(0.5)

    def test_8gb_real_uses_int4_full_fraction(self):
        assert TIERS["8gb_real"].weight_quant == "int4"
        assert TIERS["8gb_real"].memory_fraction == pytest.approx(1.0)

    def test_all_tiers_have_description(self):
        for name, spec in TIERS.items():
            assert spec.description, f"Palier {name} sans description"


class TestContextGrids:
    """Vérifie les grilles de contextes V3."""

    def test_train_contexts_sorted(self):
        assert CONTEXT_LENGTHS == sorted(CONTEXT_LENGTHS)

    def test_train_includes_key_lengths(self):
        for l in [512, 1024, 2048, 4096, 8192]:
            assert l in CONTEXT_LENGTHS

    def test_extended_contexts_present(self):
        assert 16384 in CONTEXT_LENGTHS
        assert 32768 in CONTEXT_LENGTHS

    def test_validation_contexts_disjoint_from_train(self):
        """Les contextes de validation sont-ils hors de la grille principale ?"""
        overlap = set(VALIDATION_CONTEXT_LENGTHS) & set(CONTEXT_LENGTHS)
        assert not overlap, f"Chevauchement train/val : {overlap}"

    def test_kv_levels_complete(self):
        assert set(KV_LEVELS) == {"fp16", "int8", "int4", "int2"}
