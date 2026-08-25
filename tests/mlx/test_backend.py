from __future__ import annotations

import gc
import json
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("mlx.core", reason="MLX tests require the freetoken[mlx] extra")

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.activations import swiglu

from freetoken.mlx_backend import (
    _checkpoint_storage,
    _LayerExpertSource,
    _ShardPool,
    _expert_quantization,
    _expert_cache_fraction,
    _expert_storage_bytes,
    _expert_working_set_bytes,
    _expected_projection_shapes,
    _jang_expert_layout,
    _linear,
    _make_cached_switch,
    _make_materializer,
    _max_expert_storage_bytes,
    _model_geometry,
    _projection_quantization,
    _resolve_profile_options,
    _resolve_cache_policy,
    _resolve_shard_cache_size,
    _safe_expert_cache_slots,
    _select_residency,
    _validate_draft_tokenizer,
)
from freetoken.expert_banks import ExpertBanks
from freetoken.mlx_cache import MLXOffloadMoeCache


class MLXExpertComputeTest(unittest.TestCase):
    def test_switch_returns_one_output_per_route(self):
        identity = {"weight": mx.eye(2)}
        doubled = {"weight": 2 * mx.eye(2)}
        rows = (((identity, identity, identity), (doubled, doubled, identity)),)
        cache = MLXOffloadMoeCache(
            ExpertBanks("bf16", {"experts": rows}),
            2, 2, lambda source, expert: source[expert]
        )
        switch = _make_cached_switch(mx, nn, swiglu, cache, 0, 1 << 60)
        x = mx.array([[[1.0, 2.0]]])
        indices = mx.array([[[0, 1]]])
        actual = switch(x, indices, overlap=x)
        expected = mx.stack(
            (swiglu(x, x), swiglu(2 * x, 2 * x)), axis=-2
        )
        self.assertEqual(actual.shape, (1, 1, 2, 2))
        np.testing.assert_allclose(np.array(actual), np.array(expected), rtol=1e-5)

    def test_prefill_computes_only_rows_routed_to_each_expert(self):
        identity = {"weight": mx.eye(2)}
        doubled = {"weight": 2 * mx.eye(2)}
        tripled = {"weight": 3 * mx.eye(2)}
        rows = (((
            (identity, identity, identity),
            (doubled, doubled, identity),
            (tripled, tripled, identity),
        )),)
        cache = MLXOffloadMoeCache(
            ExpertBanks("bf16", {"experts": rows}),
            3,
            1,
            lambda source, expert: source[expert],
        )
        switch = _make_cached_switch(mx, nn, swiglu, cache, 0, 1 << 60)
        x = mx.array([[[1.0, 2.0], [2.0, 1.0], [1.0, 1.0]]])
        indices = mx.array([[[0, 1], [1, 2], [2, 0]]])
        with patch("freetoken.mlx_backend._linear", wraps=_linear) as linear:
            actual = switch(x, indices)
            mx.eval(actual)

        self.assertEqual(actual.shape, (1, 3, 2, 2))
        self.assertEqual({call.args[1].shape for call in linear.call_args_list}, {(2, 2)})
        expected = mx.stack(
            (
                mx.stack((swiglu(x[:, 0], x[:, 0]), swiglu(2 * x[:, 0], 2 * x[:, 0])), axis=1),
                mx.stack((swiglu(2 * x[:, 1], 2 * x[:, 1]), swiglu(3 * x[:, 1], 3 * x[:, 1])), axis=1),
                mx.stack((swiglu(3 * x[:, 2], 3 * x[:, 2]), swiglu(x[:, 2], x[:, 2])), axis=1),
            ),
            axis=1,
        )
        np.testing.assert_allclose(np.array(actual), np.array(expected), rtol=1e-5)

    def test_prefill_releases_previous_expert_batch_before_next_load(self):
        class Projection(dict):
            pass

        first_batch_refs = []
        batch_calls = 0

        def materialize_many(_source, expert_ids):
            nonlocal batch_calls
            batch_calls += 1
            if batch_calls == 2:
                gc.collect()
                self.assertEqual(
                    sum(reference() is not None for reference in first_batch_refs),
                    1,
                    "only the expert retained by the one-slot cache may survive",
                )
            experts = []
            for expert_id in expert_ids:
                projection = Projection(weight=(expert_id + 1) * mx.eye(2))
                if batch_calls == 1:
                    first_batch_refs.append(weakref.ref(projection))
                experts.append((projection, projection, projection))
            return experts

        cache = MLXOffloadMoeCache(
            ExpertBanks("bf16", {"experts": (object(),)}),
            4,
            1,
            lambda _source, _expert: (_ for _ in ()).throw(
                AssertionError("scalar materializer used")
            ),
            materialize_many=materialize_many,
        )
        switch = _make_cached_switch(mx, nn, swiglu, cache, 0, 1 << 60)
        output = switch(
            mx.array([[[1.0, 2.0], [2.0, 1.0]]]),
            mx.array([[[0, 1], [2, 3]]]),
        )
        mx.eval(output)
        self.assertEqual(batch_calls, 2)

    def test_affine_quantized_projection_uses_packed_weight(self):
        mx.random.seed(7)
        weight = mx.random.normal((4, 32)).astype(mx.bfloat16)
        packed, scales, biases = mx.quantize(weight, group_size=32, bits=4)
        x = mx.random.normal((2, 32)).astype(mx.bfloat16)
        projection = {
            "weight": packed,
            "scales": scales,
            "biases": biases,
            "mode": "affine",
            "group_size": 32,
            "bits": 4,
        }
        actual = _linear(mx, x, projection)
        expected = mx.quantized_matmul(
            x, packed, scales, biases, transpose=True,
            group_size=32, bits=4, mode="affine",
        )
        np.testing.assert_array_equal(
            np.array(actual.astype(mx.float32)),
            np.array(expected.astype(mx.float32)),
        )

    def test_grouped_bf16_kernel_falls_back_for_float32_activations(self):
        identity = {"weight": mx.eye(2).astype(mx.bfloat16)}
        rows = ((tuple((identity, identity, identity) for _ in range(4))),)
        cache = MLXOffloadMoeCache(
            ExpertBanks("bf16", {"experts": rows}),
            4,
            4,
            lambda source, expert: source[expert],
        )
        grouped = Mock(side_effect=AssertionError("grouped kernel used"))
        switch = _make_cached_switch(
            mx, nn, swiglu, cache, 0, 1 << 60, grouped_gemv=grouped,
        )
        output = switch(
            mx.array([[[1.0, 2.0]]], dtype=mx.float32),
            mx.array([[[0, 1, 2, 3]]]),
        )
        mx.eval(output)
        grouped.assert_not_called()
        self.assertEqual(output.shape, (1, 1, 4, 2))

    def test_decode_evaluates_each_multi_layer_graph_boundary(self):
        identity = {"weight": mx.eye(2)}
        rows = tuple(
            tuple((identity, identity, identity) for _ in range(2))
            for _ in range(3)
        )
        cache = MLXOffloadMoeCache(
            ExpertBanks("bf16", {"experts": rows}),
            2,
            2,
            lambda source, expert: source[expert],
        )
        switches = [
            _make_cached_switch(
                mx, nn, swiglu, cache, layer_id, 1 << 60, eval_interval=2,
            )
            for layer_id in range(3)
        ]
        x = mx.array([[[1.0, 2.0]]])
        indices = mx.array([[[0, 1]]])
        with patch.object(mx, "eval", wraps=mx.eval) as evaluate:
            outputs = [switch(x, indices) for switch in switches]
        self.assertEqual(evaluate.call_count, 2)
        for output in outputs:
            np.testing.assert_allclose(
                np.array(output),
                np.array(mx.stack((swiglu(x, x), swiglu(x, x)), axis=-2)),
                rtol=1e-5,
            )


class ExpertQuantizationTest(unittest.TestCase):
    def test_qwen35_geometry_lives_in_text_config(self):
        config = {
            "model_type": "qwen3_5_moe",
            "hidden_size": 999,
            "text_config": {
                "hidden_size": 128,
                "num_hidden_layers": 2,
                "num_experts": 4,
                "moe_intermediate_size": 64,
            },
        }
        self.assertEqual(_model_geometry(config)["hidden_size"], 128)
        with self.assertRaisesRegex(ValueError, "text_config"):
            _model_geometry({"model_type": "qwen3_5_moe"})
        with self.assertRaisesRegex(ValueError, "supports model_type"):
            _model_geometry({"model_type": "unknown"})

    def test_global_or_expert_specific_config(self):
        global_config = {"quantization": {"group_size": 64, "bits": 4}}
        self.assertEqual(_expert_quantization(global_config), {
            "mode": "affine", "group_size": 64, "bits": 4,
        })
        specific = {
            "quantization": {"group_size": 64, "bits": 4},
            "freetoken_expert_quantization": {
                "mode": "affine", "group_size": 32, "bits": 8,
            },
        }
        self.assertEqual(_expert_quantization(specific)["bits"], 8)
        self.assertIsNone(_expert_quantization({}))

    def test_rejects_unsupported_packing(self):
        with self.assertRaisesRegex(ValueError, "supports affine"):
            _expert_quantization({
                "quantization": {"mode": "mxfp4", "group_size": 64, "bits": 4}
            })

    def test_storage_budget_includes_affine_metadata(self):
        self.assertEqual(_expert_storage_bytes(32, 64, None), 12_288)
        self.assertEqual(_expert_storage_bytes(
            64, 128, {"mode": "affine", "group_size": 64, "bits": 4},
        ), 13_824)
        mixed = _expert_quantization({
            "freetoken_expert_quantization": {
                "mode": "affine", "group_size": 64, "bits": 3,
                "projections": {"down_proj": {"bits": 4}},
            },
        })
        self.assertEqual(_projection_quantization(mixed, "up_proj")["bits"], 3)
        self.assertEqual(_projection_quantization(mixed, "down_proj")["bits"], 4)
        self.assertEqual(_expert_storage_bytes(64, 128, mixed), 11_776)
        self.assertEqual(
            _expected_projection_shapes(64, 128, "up_proj", mixed),
            {"weight": (128, 6), "scales": (128, 1), "biases": (128, 1)},
        )
        self.assertEqual(
            _expected_projection_shapes(64, 128, "down_proj", mixed),
            {"weight": (64, 16), "scales": (64, 2), "biases": (64, 2)},
        )
        with self.assertRaisesRegex(ValueError, "projection quantization"):
            _expert_quantization({
                "freetoken_expert_quantization": {
                    "mode": "affine", "group_size": 64, "bits": 3,
                    "projections": {"down_proj": 4},
                },
            })

    def test_jang_mixed_bit_storage_comes_from_reader_sources(self):
        sources = (
            SimpleNamespace(
                storage_bytes=1_769_472,
                projections=(SimpleNamespace(recipe=SimpleNamespace(bits=4)),),
            ),
            SimpleNamespace(
                storage_bytes=2_031_616,
                projections=(
                    SimpleNamespace(recipe=SimpleNamespace(bits=4)),
                    SimpleNamespace(recipe=SimpleNamespace(bits=5)),
                ),
            ),
        )
        reader = SimpleNamespace(
            num_layers=2,
            layer_source=lambda layer_id: sources[layer_id],
        )
        actual_sources, bits, expert_bytes = _jang_expert_layout(reader)
        self.assertEqual(actual_sources, sources)
        self.assertEqual(bits, [4, 5])
        self.assertEqual(expert_bytes, 2_031_616)

    def test_working_set_reserves_top_k_plus_materialization_buffer(self):
        config = {
            "model_type": "qwen2_moe",
            "hidden_size": 16,
            "moe_intermediate_size": 8,
            "num_experts_per_tok": 4,
        }
        expert_bytes, top_k, working_set = _expert_working_set_bytes(config)
        self.assertEqual(top_k, 4)
        self.assertEqual(working_set, 5 * expert_bytes)
        _, _, performance_working_set = _expert_working_set_bytes(
            config, eval_interval=8,
        )
        self.assertEqual(performance_working_set, 33 * expert_bytes)

    def test_cache_slots_reserve_a_complete_top_k_miss_batch(self):
        self.assertEqual(_safe_expert_cache_slots(5_000, 1_000, 4, 99), 1)
        self.assertEqual(_safe_expert_cache_slots(8_000, 1_000, 4, 99), 4)
        self.assertEqual(
            _safe_expert_cache_slots(
                34_000, 1_000, 4, 99, eval_interval=8,
            ),
            2,
        )
        with self.assertRaisesRegex(RuntimeError, "multi-layer graph"):
            _safe_expert_cache_slots(4_000, 1_000, 4, 99)

    def test_profile_resolution_is_shared_and_pure(self):
        self.assertEqual(
            _resolve_profile_options(
                profile="stable", eval_interval=3,
                grouped_gemv=None, async_overlap=None,
            ),
            (3, False, False),
        )
        self.assertEqual(
            _resolve_profile_options(
                profile="performance", eval_interval=1,
                grouped_gemv=None, async_overlap=False,
            ),
            (8, True, False),
        )

    def test_quantized_shard_cache_keeps_mappings_but_bf16_stays_small(self):
        self.assertEqual(_resolve_shard_cache_size(
            None, quantized_experts=True, num_shards=12,
        ), 8)
        self.assertEqual(_resolve_shard_cache_size(
            None, quantized_experts=True, num_shards=2,
        ), 2)
        self.assertEqual(_resolve_shard_cache_size(
            None, quantized_experts=False, num_shards=8,
        ), 1)
        self.assertEqual(_resolve_shard_cache_size(
            3, quantized_experts=False, num_shards=8,
        ), 3)

    def test_adaptive_policy_is_limited_to_quantized_performance_profile(self):
        self.assertEqual(_resolve_cache_policy(
            "auto", profile="performance", quantized_experts=True,
        ), "slru")
        self.assertEqual(_resolve_cache_policy(
            "auto", profile="stable", quantized_experts=True,
        ), "lru")
        self.assertEqual(_resolve_cache_policy(
            "auto", profile="performance", quantized_experts=False,
        ), "lru")
        self.assertEqual(_resolve_cache_policy(
            "slru", profile="stable", quantized_experts=False,
        ), "slru")

    def test_performance_profile_uses_spare_budget_for_bf16_experts(self):
        self.assertEqual(_expert_cache_fraction(
            profile="stable", quantized_experts=False,
        ), 0.20)
        self.assertEqual(_expert_cache_fraction(
            profile="performance", quantized_experts=False,
        ), 0.50)
        self.assertEqual(_expert_cache_fraction(
            profile="performance", quantized_experts=True,
        ), 0.40)


class DraftTokenizerTest(unittest.TestCase):
    class Tokenizer:
        bos_token_id = None
        eos_token_id = 2
        pad_token_id = None

        def __init__(self, vocab):
            self.vocab = vocab

        def get_vocab(self):
            return self.vocab

    def test_matching_token_ids_are_accepted(self):
        _validate_draft_tokenizer(
            self.Tokenizer({"hello": 1}), self.Tokenizer({"hello": 1})
        )

    def test_mismatched_vocabulary_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            _validate_draft_tokenizer(
                self.Tokenizer({"hello": 1}), self.Tokenizer({"hello": 2})
            )


class ResidencySelectionTest(unittest.TestCase):
    class FakeMX:
        @staticmethod
        def device_info():
            return {
                "max_recommended_working_set_size": 12 << 30,
                "memory_size": 16 << 30,
            }

    @staticmethod
    def args(residency="auto"):
        return SimpleNamespace(
            residency=residency,
            memory_limit_gb=None,
            system_headroom_gb=2.0,
        )

    def make_model(self, root: Path, *, mixed=False, size_bytes=None):
        model = root / "model"
        model.mkdir()
        config = {
            "model_type": "qwen2_moe",
            "hidden_size": 2,
            "moe_intermediate_size": 4,
            "num_experts_per_tok": 4,
        }
        if mixed:
            config["freetoken_expert_quantization"] = {
                "mode": "affine", "group_size": 64, "bits": 4,
            }
        (model / "config.json").write_text(json.dumps(config))
        payload_size = size_bytes or 7
        tensor_name = (
            "model.layers.0.mlp.experts.0.up_proj.weight"
            if size_bytes is not None else "model.embed_tokens.weight"
        )
        header = json.dumps({
            tensor_name: {
                "dtype": "U8", "shape": [payload_size],
                "data_offsets": [0, payload_size],
            },
        }).encode()
        weights = model / "model-01.safetensors"
        with weights.open("wb") as stream:
            stream.write(len(header).to_bytes(8, "little"))
            stream.write(header)
            stream.truncate(8 + len(header) + payload_size)
        return model

    def test_checkpoint_storage_excludes_qwen35_stacked_experts(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            expert_name = (
                "language_model.model.layers.0.mlp.switch_mlp."
                "gate_proj.weight"
            )
            dense_name = "language_model.model.embed_tokens.weight"
            header = json.dumps({
                expert_name: {
                    "dtype": "U8", "shape": [32], "data_offsets": [0, 32],
                },
                dense_name: {
                    "dtype": "U8", "shape": [8], "data_offsets": [32, 40],
                },
            }).encode()
            weights = model / "model.safetensors"
            with weights.open("wb") as stream:
                stream.write(len(header).to_bytes(8, "little"))
                stream.write(header)
                stream.truncate(8 + len(header) + 40)
            checkpoint_bytes, dense_bytes = _checkpoint_storage(model)
        self.assertEqual(checkpoint_bytes, 8 + len(header) + 40)
        self.assertEqual(dense_bytes, 8)

    @patch("freetoken.mlx_backend._memory_pressure_available")
    def test_auto_uses_resident_when_estimate_fits(self, available):
        available.return_value = 14 << 30
        with tempfile.TemporaryDirectory() as directory:
            model = self.make_model(Path(directory), size_bytes=6 << 30)
            decision = _select_residency(
                self.args(), model, None, self.FakeMX,
            )
        self.assertEqual(decision["selected"], "resident")
        self.assertEqual(decision["reason"], "resident_is_safe")

    @patch("freetoken.mlx_backend._memory_pressure_available")
    def test_auto_forces_mixed_checkpoint_through_freetoken(self, available):
        available.return_value = 14 << 30
        with tempfile.TemporaryDirectory() as directory:
            model = self.make_model(Path(directory), mixed=True)
            decision = _select_residency(
                self.args(), model, None, self.FakeMX,
            )
        self.assertEqual(decision["selected"], "offload")
        self.assertIn("requires_freetoken", decision["reason"])

    @patch("freetoken.mlx_backend._memory_pressure_available")
    def test_auto_preserves_headroom_during_memory_pressure(self, available):
        available.return_value = 7 << 30
        with tempfile.TemporaryDirectory() as directory:
            model = self.make_model(Path(directory), size_bytes=6 << 30)
            decision = _select_residency(
                self.args(), model, None, self.FakeMX,
            )
        self.assertEqual(decision["selected"], "offload")
        self.assertIn("current_pressure", decision["reason"])

    @patch("freetoken.mlx_backend._memory_pressure_available")
    def test_offload_reserves_full_draft_from_expert_cache(self, available):
        available.return_value = 14 << 30
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = self.make_model(root)
            draft = root / "draft"
            draft.mkdir()
            (draft / "model.safetensors").write_bytes(b"d" * 1024)
            decision = _select_residency(
                self.args("offload"), model, draft, self.FakeMX,
            )
        self.assertGreater(decision["offload_draft_reserve_bytes"], 1024)
        self.assertEqual(
            decision["offload_expert_cache_budget_bytes"],
            min(
                int(decision["offload_total_budget_bytes"] * 0.20),
                decision["offload_total_budget_bytes"]
                - decision["offload_base_reserve_bytes"]
                - decision["offload_draft_reserve_bytes"],
            ),
        )

    @patch("freetoken.mlx_backend._memory_pressure_available")
    def test_refuses_to_start_when_offload_cannot_preserve_headroom(self, available):
        available.return_value = 2 << 30
        with tempfile.TemporaryDirectory() as directory:
            model = self.make_model(Path(directory))
            with self.assertRaisesRegex(RuntimeError, "insufficient safe memory"):
                _select_residency(
                    self.args("offload"), model, None, self.FakeMX,
                )


class ShardPoolTest(unittest.TestCase):
    def test_selected_array_is_removed_from_retained_mapping(self):
        first = object()
        second = object()

        class FakeMX:
            calls = 0

            @classmethod
            def load(cls, path):
                cls.calls += 1
                return {"first": first, "second": second}

        pool = _ShardPool(FakeMX, capacity=1)
        self.assertIs(pool.take("shard", "first"), first)
        self.assertNotIn("first", pool._mappings["shard"])
        self.assertIs(pool.take("shard", "second"), second)
        self.assertEqual((pool.opens, pool.hits, FakeMX.calls), (1, 1, 1))

        # A consumed key requires a fresh parse instead of being kept alive by
        # the shard pool after the expert cache releases it.
        self.assertIs(pool.take("shard", "first"), first)
        self.assertEqual((pool.opens, FakeMX.calls), (2, 2))

    def test_lazy_materializer_defers_array_evaluation(self):
        class Array:
            pass

        class FakeMX:
            array = Array
            eval_calls = 0

            @staticmethod
            def load(path):
                return {"up": Array(), "gate": Array(), "down": Array()}

            @classmethod
            def eval(cls, *arrays):
                cls.eval_calls += 1

        refs = (
            {"weight": ("shard", "up"), "bits": 4},
            {"weight": ("shard", "gate")},
            {"weight": ("shard", "down")},
        )
        source = _LayerExpertSource((refs,))
        pool = _ShardPool(FakeMX, capacity=0)

        expert = _make_materializer(FakeMX, pool, eager=False)(source, 0)
        self.assertEqual(FakeMX.eval_calls, 0)
        self.assertEqual(expert[0]["bits"], 4)
        _make_materializer(FakeMX, pool, eager=True)(source, 0)
        self.assertEqual(FakeMX.eval_calls, 1)


if __name__ == "__main__":
    unittest.main()
