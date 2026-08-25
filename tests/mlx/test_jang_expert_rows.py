from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("mlx.core", reason="MLX tests require the freetoken[mlx] extra")

import mlx.core as mx
from safetensors import safe_open as real_safe_open

from freetoken.mlx_models.qwen3_5_moe import JangExpertReader


PREFIX = "language_model.model.layers.0.mlp.switch_mlp"
PROJECTION_BITS = {"gate_proj": 4, "up_proj": 5, "down_proj": 4}


def _assert_array_equal(actual: mx.array, expected: mx.array) -> None:
    if actual.dtype == mx.bfloat16:
        actual = actual.view(mx.uint16)
        expected = expected.view(mx.uint16)
    np.testing.assert_array_equal(np.array(actual), np.array(expected))


def _make_checkpoint(root: Path) -> tuple[dict, dict[str, tuple[mx.array, ...]]]:
    num_experts = 2
    width = 64
    tensors: dict[str, mx.array] = {}
    rows: dict[str, tuple[mx.array, ...]] = {}
    for projection, bits in PROJECTION_BITS.items():
        values = (
            mx.arange(num_experts * width * width, dtype=mx.float32)
            .reshape(num_experts, width, width)
            .astype(mx.bfloat16)
        )
        packed = mx.quantize(values, group_size=64, bits=bits, mode="affine")
        mx.eval(*packed)
        rows[projection] = packed
        for field, value in zip(("weight", "scales", "biases"), packed, strict=True):
            tensors[f"{PREFIX}.{projection}.{field}"] = value

    shard_a_names = {
        f"{PREFIX}.gate_proj.weight",
        f"{PREFIX}.gate_proj.scales",
        f"{PREFIX}.gate_proj.biases",
        f"{PREFIX}.down_proj.weight",
    }
    shards = {
        "model-00001-of-00002.safetensors": {
            name: value for name, value in tensors.items() if name in shard_a_names
        },
        "model-00002-of-00002.safetensors": {
            name: value for name, value in tensors.items() if name not in shard_a_names
        },
    }
    weight_map = {}
    for shard_name, shard_tensors in shards.items():
        mx.eval(*shard_tensors.values())
        mx.save_safetensors(str(root / shard_name), shard_tensors)
        weight_map.update({name: shard_name for name in shard_tensors})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    quantization = {
        "group_size": 64,
        "bits": 4,
        "mode": "affine",
        f"{PREFIX}.gate_proj": {
            "group_size": 64, "bits": 4, "mode": "affine",
        },
        f"{PREFIX}.up_proj": {
            "group_size": 64, "bits": 5, "mode": "affine",
        },
        f"{PREFIX}.down_proj": {
            "group_size": 64, "bits": 4, "mode": "affine",
        },
    }
    config = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": {
            "num_hidden_layers": 1,
            "num_experts": num_experts,
            "hidden_size": width,
            "moe_intermediate_size": width,
        },
        "quantization": quantization,
        "quantization_config": json.loads(json.dumps(quantization)),
    }
    return config, rows


class _SliceSpy:
    def __init__(self, raw, name: str, calls: list):
        self._raw = raw
        self._name = name
        self._calls = calls

    def get_shape(self):
        return self._raw.get_shape()

    def get_dtype(self):
        return self._raw.get_dtype()

    def __getitem__(self, index):
        self._calls.append((self._name, index))
        return self._raw[index]


class _HandleSpy:
    def __init__(self, raw, calls: list):
        self._raw = raw
        self._calls = calls

    def keys(self):
        return self._raw.keys()

    def get_slice(self, name: str):
        return _SliceSpy(self._raw.get_slice(name), name, self._calls)


class _OpenSpy:
    def __init__(self, path, calls: list, opened: list, **kwargs):
        self._context = real_safe_open(path, **kwargs)
        self._calls = calls
        self._opened = opened
        self._path = Path(path)

    def __enter__(self):
        self._opened.append(self._path.name)
        return _HandleSpy(self._context.__enter__(), self._calls)

    def __exit__(self, *args):
        return self._context.__exit__(*args)


def test_reads_one_mixed_precision_expert_row_from_two_indexed_shards(tmp_path):
    config, expected = _make_checkpoint(tmp_path)
    reader = JangExpertReader.from_model_path(tmp_path, config)
    source = reader.layer_source(0)
    calls = []
    opened = []
    reads = []
    real_pread = os.pread

    def open_spy(path, **kwargs):
        return _OpenSpy(path, calls, opened, **kwargs)

    def pread_spy(descriptor, size, offset):
        reads.append((size, offset))
        return real_pread(descriptor, size, offset)

    with (
        patch("freetoken.mlx_models.qwen3_5_moe.safe_open", side_effect=open_spy),
        patch("freetoken.mlx_models.qwen3_5_moe.os.pread", side_effect=pread_spy),
        patch(
            "freetoken.mlx_models.qwen3_5_moe.mx.eval", wraps=mx.eval,
        ) as evaluate,
    ):
        up, gate, down = reader.materialize(source, 1)

    materialized = {"up_proj": up, "gate_proj": gate, "down_proj": down}
    for projection, fields in materialized.items():
        packed = expected[projection]
        assert fields["mode"] == "affine"
        assert fields["bits"] == PROJECTION_BITS[projection]
        assert fields["group_size"] == 64
        for field, wanted in zip(("weight", "scales", "biases"), packed, strict=True):
            _assert_array_equal(fields[field], wanted[1])

    assert opened == []
    assert calls == []
    assert len(reads) == 9
    assert sum(size for size, _ in reads) == source.storage_bytes
    assert evaluate.call_count == 1
    assert reader.expert_storage_bytes(0) == sum(
        value[1].nbytes
        for projection in expected.values()
        for value in projection
    )


def test_reads_multiple_experts_with_one_evaluation_boundary(tmp_path):
    config, expected = _make_checkpoint(tmp_path)
    reader = JangExpertReader.from_model_path(tmp_path, config)
    with patch(
        "freetoken.mlx_models.qwen3_5_moe.mx.eval", wraps=mx.eval,
    ) as evaluate:
        experts = reader.materialize_many(reader.layer_source(0), [0, 1])

    assert len(experts) == 2
    assert evaluate.call_count == 1
    for expert_id, expert in enumerate(experts):
        for projection_name, fields in zip(
            ("up_proj", "gate_proj", "down_proj"), expert, strict=True,
        ):
            for field, wanted in zip(
                ("weight", "scales", "biases"),
                expected[projection_name],
                strict=True,
            ):
                _assert_array_equal(fields[field], wanted[expert_id])


def _replace_tensor(root: Path, name: str, value: mx.array) -> None:
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    shard_path = root / index["weight_map"][name]
    shard = dict(mx.load(str(shard_path)))
    mx.eval(*shard.values(), value)
    shard[name] = value
    replacement = shard_path.with_name(f"replacement-{shard_path.name}")
    mx.save_safetensors(str(replacement), shard)
    replacement.replace(shard_path)


def test_rejects_wrong_packed_shape(tmp_path):
    config, _ = _make_checkpoint(tmp_path)
    bad_name = f"{PREFIX}.up_proj.weight"
    _replace_tensor(tmp_path, bad_name, mx.zeros((2, 64, 8), dtype=mx.uint32))

    with pytest.raises(ValueError, match="wrong shape"):
        JangExpertReader.from_model_path(tmp_path, config)


def test_rejects_wrong_packed_dtype(tmp_path):
    config, _ = _make_checkpoint(tmp_path)
    bad_name = f"{PREFIX}.up_proj.weight"
    _replace_tensor(tmp_path, bad_name, mx.zeros((2, 64, 10), dtype=mx.int32))

    with pytest.raises(TypeError, match="wrong dtype"):
        JangExpertReader.from_model_path(tmp_path, config)


def test_rejects_index_shard_that_escapes_model_directory(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    config, _ = _make_checkpoint(model)
    index_path = model / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    first_name = next(iter(index["weight_map"]))
    index["weight_map"][first_name] = "../outside.safetensors"
    (tmp_path / "outside.safetensors").write_bytes(
        (model / "model-00001-of-00002.safetensors").read_bytes()
    )
    index_path.write_text(json.dumps(index), encoding="utf-8")

    with pytest.raises(ValueError, match="escapes the model directory"):
        JangExpertReader.from_model_path(model, config)


def test_rejects_divergent_quantization_config(tmp_path):
    config, _ = _make_checkpoint(tmp_path)
    config["quantization_config"][f"{PREFIX}.up_proj"]["bits"] = 4

    with pytest.raises(ValueError, match="must exactly match"):
        JangExpertReader.from_model_path(tmp_path, config)


def test_import_is_torch_and_transformers_free_in_fresh_process():
    code = """
import sys
from freetoken.mlx_models.qwen3_5_moe import JangExpertReader
assert JangExpertReader is not None
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
"""
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
