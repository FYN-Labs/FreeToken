from __future__ import annotations

import json
from copy import deepcopy
from unittest.mock import patch

import pytest

pytest.importorskip("mlx.core", reason="MLX tests require the freetoken[mlx] extra")

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.generate import stream_generate
from mlx_lm.models.activations import swiglu
from mlx_lm.models.qwen3_5_moe import Model, ModelArgs
from mlx_lm.utils import load_config

from freetoken.mlx_backend import (
    _shard_access_report,
    load_model_with_freetoken_cache,
)


PREFIX = "language_model.model.layers.0.mlp.switch_mlp"


def _tiny_config() -> dict:
    quantization = {
        "group_size": 64,
        "bits": 4,
        "mode": "affine",
        f"{PREFIX}.up_proj": {
            "group_size": 64,
            "bits": 5,
            "mode": "affine",
        },
    }
    return {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "eos_token_id": 2,
        "quantization": quantization,
        "quantization_config": deepcopy(quantization),
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "vocab_size": 256,
            "max_position_embeddings": 256,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 1,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "decoder_sparse_step": 1,
            "shared_expert_intermediate_size": 64,
            "moe_intermediate_size": 64,
            "norm_topk_prob": True,
            "tie_word_embeddings": False,
            "attention_bias": False,
            "rope_parameters": {
                "type": "default",
                "rope_theta": 10_000,
                "partial_rotary_factor": 0.25,
            },
        },
    }


def _write_tiny_checkpoint(root, *, omit_dense: str | None = None) -> dict:
    mx.random.seed(7)
    config = _tiny_config()
    model = Model(ModelArgs.from_dict(config))
    original = dict(tree_flatten(model.parameters()))

    experts = {}
    for projection, bits in (
        ("up_proj", 5),
        ("gate_proj", 4),
        ("down_proj", 4),
    ):
        packed = mx.quantize(
            original[f"{PREFIX}.{projection}.weight"].astype(mx.bfloat16),
            group_size=64,
            bits=bits,
            mode="affine",
        )
        for field, value in zip(
            ("weight", "scales", "biases"), packed, strict=True,
        ):
            experts[f"{PREFIX}.{projection}.{field}"] = value
    mx.eval(*experts.values())

    nn.quantize(
        model,
        group_size=64,
        bits=4,
        mode="affine",
        class_predicate=lambda path, module: (
            ".mlp.switch_mlp." not in path
            and hasattr(module, "to_quantized")
        ),
    )
    dense = {
        name: value
        for name, value in tree_flatten(model.parameters())
        if ".mlp.switch_mlp." not in name
    }
    if omit_dense is not None:
        dense.pop(omit_dense)
    mx.eval(*dense.values())

    shards = {
        "model-00001-of-00003.safetensors": dense,
        "model-00002-of-00003.safetensors": {
            name: value for name, value in experts.items() if ".up_proj." in name
        },
        "model-00003-of-00003.safetensors": {
            name: value for name, value in experts.items() if ".up_proj." not in name
        },
    }
    weight_map = {}
    for shard_name, tensors in shards.items():
        mx.save_safetensors(str(root / shard_name), tensors)
        weight_map.update({name: shard_name for name in tensors})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8",
    )
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return config


class _Tokenizer:
    chat_template = None
    eos_token_id = 2
    bos_token_id = 1
    pad_token_id = 0

    @staticmethod
    def get_vocab():
        return {str(index): index for index in range(256)}


def test_mixed_jang_checkpoint_runs_full_qwen35_forward(tmp_path):
    _write_tiny_checkpoint(tmp_path)
    imports = (
        mx,
        nn,
        stream_generate,
        swiglu,
        lambda *args, **kwargs: _Tokenizer(),
        load_config,
    )
    with patch("freetoken.mlx_backend._mlx_imports", return_value=imports):
        loaded = load_model_with_freetoken_cache(
            str(tmp_path),
            2,
            verbose=False,
            memory_limit_gb=4,
            allocator_cache_mb=64,
            expert_cache_budget_bytes=64 << 20,
        )

    model, cache, shard_access, backend_info = (
        loaded[2], loaded[4], loaded[6], loaded[7]
    )
    logits = model(mx.array([[1]], dtype=mx.int32))
    mx.eval(logits)

    assert logits.shape == (1, 1, 256)
    assert bool(mx.all(mx.isfinite(logits)).item())
    assert cache.stats() == {
        "hits": 0,
        "misses": 1,
        "loads": 1,
        "evictions": 0,
        "resident": 1,
        "capacity": 2,
    }
    assert backend_info["expert_quantization"] == {
        "mode": "affine",
        "group_size": 64,
        "bits": [4, 5],
        "scope": "module_path",
    }
    assert _shard_access_report(shard_access) == {
        "strategy": "safetensors_pread",
        "capacity": 0,
    }


def test_qwen35_loader_rejects_incomplete_dense_checkpoint(tmp_path):
    _write_tiny_checkpoint(
        tmp_path, omit_dense="language_model.lm_head.weight",
    )
    imports = (
        mx,
        nn,
        stream_generate,
        swiglu,
        lambda *args, **kwargs: _Tokenizer(),
        load_config,
    )
    with patch("freetoken.mlx_backend._mlx_imports", return_value=imports):
        with pytest.raises(ValueError, match="dense checkpoint does not match"):
            load_model_with_freetoken_cache(
                str(tmp_path),
                2,
                verbose=False,
                memory_limit_gb=4,
                allocator_cache_mb=64,
                expert_cache_budget_bytes=64 << 20,
            )
