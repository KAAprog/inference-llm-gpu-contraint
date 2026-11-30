"""
tests/test_v3_benchmark_cpu.py — Tests unitaires V3 sans GPU/torch.

Les fonctions get_kv_metadata, get_cache_config_dict et save_result_to_csv
n'ont aucune dépendance runtime envers torch ou transformers : on les importe
directement depuis v3_benchmark en simulant les modules manquants.

Lance avec : python -m pytest tests/ -v
"""

import csv
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from v3_config import V3_CSV_FIELDS


# ---------------------------------------------------------------------------
# Stub léger pour permettre l'import de v3_benchmark sans torch/transformers
# ---------------------------------------------------------------------------

def _stub_torch():
    """Injecte des stubs minimaux de torch dans sys.modules si absent."""
    if "torch" in sys.modules:
        return
    torch_stub = types.ModuleType("torch")
    torch_stub.float16 = "float16"
    torch_stub.manual_seed = lambda s: None

    cuda_stub = types.SimpleNamespace(
        is_available=lambda: False,
        OutOfMemoryError=RuntimeError,
        synchronize=lambda: None,
        empty_cache=lambda: None,
        reset_peak_memory_stats=lambda: None,
        set_per_process_memory_fraction=lambda f, d: None,
        memory_allocated=lambda: 0,
        memory_reserved=lambda: 0,
        max_memory_allocated=lambda: 0,
        max_memory_reserved=lambda: 0,
        get_device_properties=lambda i: types.SimpleNamespace(total_memory=0),
        manual_seed_all=lambda s: None,
    )
    torch_stub.cuda = cuda_stub
    torch_stub.no_grad = lambda: _NullCtx()
    torch_stub.tensor = lambda *a, **kw: None

    backends_stub = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            enable_flash_sdp=lambda v: None,
            enable_mem_efficient_sdp=lambda v: None,
            enable_math_sdp=lambda v: None,
        )
    )
    torch_stub.backends = backends_stub
    torch_stub.Tensor = object
    torch_stub.long = "long"

    sys.modules["torch"] = torch_stub

    F_stub = types.ModuleType("torch.nn.functional")
    F_stub.cross_entropy = lambda *a, **kw: None
    sys.modules["torch.nn"] = types.ModuleType("torch.nn")
    sys.modules["torch.nn.functional"] = F_stub

    # transformers stubs
    for mod_name in [
        "transformers",
        "transformers.cache_utils",
        "transformers.generation",
        "transformers.generation.streamers",
    ]:
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)

    class _BaseStreamer:
        def put(self, v): pass
        def end(self): pass

    sys.modules["transformers.generation.streamers"].BaseStreamer = _BaseStreamer
    sys.modules["transformers.cache_utils"].DynamicCache = object
    sys.modules["transformers.cache_utils"].QuantizedCache = object

    tr = sys.modules["transformers"]
    tr.AutoModelForCausalLM = object
    tr.AutoTokenizer = object

    class _BnBConfig:
        def __init__(self, **kw): pass

    tr.BitsAndBytesConfig = _BnBConfig


class _NullCtx:
    def __enter__(self): return self
    def __exit__(self, *a): pass


_stub_torch()

# Import après les stubs
import v3_benchmark as bm  # noqa: E402


# ---------------------------------------------------------------------------
# get_kv_metadata
# ---------------------------------------------------------------------------

class TestGetKvMetadata:
    def test_fp16_backend_is_native(self):
        assert bm.get_kv_metadata("fp16")["kv_backend"] == "native_fp16"

    def test_fp16_no_hqq_params(self):
        meta = bm.get_kv_metadata("fp16")
        assert meta["kv_group_size"] == 0
        assert meta["kv_residual_length"] == 0
        assert meta["kv_axis_key"] == 0
        assert meta["kv_axis_value"] == 0

    def test_int8_uses_hqq(self):
        assert bm.get_kv_metadata("int8")["kv_backend"] == "hqq"

    def test_int4_uses_hqq(self):
        assert bm.get_kv_metadata("int4")["kv_backend"] == "hqq"

    def test_int2_uses_hqq(self):
        assert bm.get_kv_metadata("int2")["kv_backend"] == "hqq"

    def test_hqq_axes_propagated(self):
        for kv in ["int8", "int4", "int2"]:
            meta = bm.get_kv_metadata(kv, axis_key=0, axis_value=0)
            assert meta["kv_axis_key"] == 0
            assert meta["kv_axis_value"] == 0

    def test_hqq_custom_group_size(self):
        assert bm.get_kv_metadata("int4", group_size=32)["kv_group_size"] == 32

    def test_hqq_residual_length(self):
        assert bm.get_kv_metadata("int4", residual_length=64)["kv_residual_length"] == 64

    def test_all_hqq_fields_present(self):
        required = ["kv_backend", "kv_group_size", "kv_residual_length",
                    "kv_axis_key", "kv_axis_value"]
        for kv in ["fp16", "int8", "int4", "int2"]:
            meta = bm.get_kv_metadata(kv)
            for key in required:
                assert key in meta, f"Champ '{key}' manquant pour {kv}"


# ---------------------------------------------------------------------------
# get_cache_config_dict
# ---------------------------------------------------------------------------

class TestGetCacheConfigDict:
    def test_fp16_empty_dict(self):
        assert bm.get_cache_config_dict("fp16") == {}

    def test_int8_uses_hqq_8bits(self):
        cfg = bm.get_cache_config_dict("int8")
        assert cfg["cache_implementation"] == "quantized"
        assert cfg["cache_config"]["backend"] == "hqq"
        assert cfg["cache_config"]["nbits"] == 8

    def test_int4_uses_hqq_4bits(self):
        assert bm.get_cache_config_dict("int4")["cache_config"]["nbits"] == 4

    def test_int2_uses_hqq_2bits(self):
        assert bm.get_cache_config_dict("int2")["cache_config"]["nbits"] == 2

    def test_no_quanto_anywhere(self):
        for kv in ["int8", "int4", "int2"]:
            cfg = bm.get_cache_config_dict(kv)
            assert cfg["cache_config"]["backend"] != "quanto", f"Quanto détecté pour {kv}"

    def test_group_size_in_cache_config(self):
        assert bm.get_cache_config_dict("int4", group_size=32)["cache_config"]["q_group_size"] == 32

    def test_residual_length_in_cache_config(self):
        assert bm.get_cache_config_dict("int4", residual_length=64)["cache_config"]["residual_length"] == 64

    def test_axis_key_in_cache_config(self):
        assert bm.get_cache_config_dict("int4", axis_key=0)["cache_config"]["axis_key"] == 0

    def test_unknown_kv_raises(self):
        with pytest.raises(ValueError):
            bm.get_cache_config_dict("int16")


# ---------------------------------------------------------------------------
# V3_CSV_FIELDS completeness
# ---------------------------------------------------------------------------

class TestCsvFieldsCompleteness:
    def test_all_expected_columns_present(self):
        required = [
            "machine", "tier", "model_name",
            "physical_vram_mb", "effective_vram_mb", "memory_fraction",
            "weight_quantization", "kv_quantization",
            "kv_backend", "kv_group_size", "kv_residual_length",
            "kv_axis_key", "kv_axis_value",
            "flash_attention", "attn_impl_resolved",
            "context_length", "max_new_tokens",
            "vram_inference_mb", "vram_reserved_mb",
            "ttft_ms_mean", "ttft_ms_std",
            "throughput_tok_s_mean", "throughput_tok_s_std",
            "perplexity_mean", "perplexity_std",
            "ppl_num_segments", "ppl_eval_window",
            "status",
        ]
        for col in required:
            assert col in V3_CSV_FIELDS, f"Colonne manquante : '{col}'"

    def test_no_duplicate_columns(self):
        assert len(V3_CSV_FIELDS) == len(set(V3_CSV_FIELDS))


# ---------------------------------------------------------------------------
# save_result_to_csv (I/O, sans GPU)
# ---------------------------------------------------------------------------

class TestSaveResultToCsv:
    def _dummy_result(self, ctx: int = 512, kv: str = "int4") -> dict:
        base = {f: "NA" for f in V3_CSV_FIELDS}
        base.update({
            "machine": "TEST-HOST",
            "tier": "16gb",
            "model_name": "test-model",
            "kv_quantization": kv,
            "context_length": ctx,
            "status": "OK",
        })
        return base

    def test_creates_file_with_header(self, tmp_path):
        p = tmp_path / "results" / "test.csv"
        bm.save_result_to_csv(self._dummy_result(), p)
        assert p.exists()
        with open(p, encoding="utf-8") as f:
            assert list(csv.DictReader(f).fieldnames) == V3_CSV_FIELDS

    def test_appends_without_duplicate_header(self, tmp_path):
        p = tmp_path / "results" / "test.csv"
        bm.save_result_to_csv(self._dummy_result(512), p)
        bm.save_result_to_csv(self._dummy_result(1024), p)
        with open(p, encoding="utf-8") as f:
            lines = f.readlines()
        assert len(lines) == 3  # 1 header + 2 données

    def test_round_trip_context_length(self, tmp_path):
        p = tmp_path / "results" / "test.csv"
        bm.save_result_to_csv(self._dummy_result(ctx=4096), p)
        with open(p, encoding="utf-8") as f:
            row = list(csv.DictReader(f))[0]
        assert row["context_length"] == "4096"

    def test_oom_status_written(self, tmp_path):
        p = tmp_path / "results" / "test.csv"
        r = self._dummy_result()
        r["status"] = "OOM_CUDA"
        r["vram_inference_mb"] = "OOM"
        bm.save_result_to_csv(r, p)
        with open(p, encoding="utf-8") as f:
            row = list(csv.DictReader(f))[0]
        assert row["status"] == "OOM_CUDA"
        assert row["vram_inference_mb"] == "OOM"
