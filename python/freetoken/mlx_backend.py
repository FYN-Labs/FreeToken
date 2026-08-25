"""FreeToken expert offload for supported MLX MoE models on Apple Silicon."""

from __future__ import annotations

import argparse
import glob
import json
import platform
import re
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

from freetoken.expert_banks import ExpertBanks
from freetoken.mlx_cache import MLXOffloadMoeCache

SUPPORTED_MODEL_TYPES = frozenset({"qwen2_moe", "qwen3_5_moe"})
EXPERT_WEIGHT_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(up_proj|gate_proj|down_proj)\.(weight|scales|biases|bias)$"
)
STACKED_EXPERT_WEIGHT_RE = re.compile(
    r"^language_model\.model\.layers\.(\d+)\.mlp\.switch_mlp\."
    r"(up_proj|gate_proj|down_proj)\.(weight|scales|biases)$"
)


def _is_expert_tensor(name: str) -> bool:
    return bool(EXPERT_WEIGHT_RE.match(name) or STACKED_EXPERT_WEIGHT_RE.match(name))


def _mlx_imports():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("the MLX backend requires Apple Silicon (macOS arm64)")
    try:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm.generate import stream_generate
        from mlx_lm.models.activations import swiglu
        from mlx_lm.tokenizer_utils import load as load_tokenizer
        from mlx_lm.utils import load_config
    except ImportError as exc:
        raise RuntimeError("MLX backend dependencies are missing; install freetoken[mlx]") from exc
    return mx, nn, stream_generate, swiglu, load_tokenizer, load_config


def _model_classes(model_type: str):
    if model_type == "qwen2_moe":
        from mlx_lm.models.qwen2_moe import Model, ModelArgs
    elif model_type == "qwen3_5_moe":
        from mlx_lm.models.qwen3_5_moe import Model, ModelArgs
    else:
        supported = ", ".join(sorted(SUPPORTED_MODEL_TYPES))
        raise ValueError(
            f"MLX backend supports model_type in {{{supported}}}; got {model_type!r}"
        )
    return Model, ModelArgs


def _model_geometry(config: dict[str, Any]) -> dict[str, Any]:
    model_type = config.get("model_type")
    if model_type not in SUPPORTED_MODEL_TYPES:
        _model_classes(str(model_type))
    if model_type == "qwen3_5_moe":
        text_config = config.get("text_config")
        if not isinstance(text_config, dict):
            raise ValueError("qwen3_5_moe requires a text_config object")
        return text_config
    return config


class _LayerExpertSource:
    """FreeToken bank containing paths/keys, never resident expert arrays."""

    def __init__(self, rows: tuple[Any, ...]):
        self.rows = rows


class _ShardPool:
    """Small LRU of parsed safetensors mappings without resident expert rows."""

    def __init__(self, mx, capacity: int, timing: dict[str, int] | None = None):
        self.mx = mx
        self.capacity = capacity
        self._mappings = OrderedDict()
        self.opens = 0
        self.hits = 0
        self.timing = timing

    def take(self, path: str, key: str):
        mapping = self._mappings.pop(path, None)
        if mapping is None or key not in mapping:
            started = time.perf_counter_ns()
            mapping = self.mx.load(path)
            if self.timing is not None:
                self.timing["shard_open_ns"] += time.perf_counter_ns() - started
            self.opens += 1
        else:
            self.hits += 1
        # Removing the selected row is essential: after expert-cache eviction,
        # the parsed shard mapping must not keep its evaluated Metal array alive.
        value = mapping.pop(key)
        self._mappings[path] = mapping
        while len(self._mappings) > self.capacity:
            self._mappings.popitem(last=False)
        return value

    def clear(self):
        self._mappings.clear()


def _make_materializer(mx, shard_pool: _ShardPool, eager: bool = True):
    def materialize(source: _LayerExpertSource, expert_id: int):
        refs = source.rows[expert_id]
        expert = []
        local_loaded = {}
        for projection in refs:
            fields = {}
            for field, reference in projection.items():
                if not isinstance(reference, tuple):
                    fields[field] = reference
                    continue
                path, key = reference
                if shard_pool.capacity == 0:
                    if path not in local_loaded:
                        local_loaded[path] = mx.load(path)
                    fields[field] = local_loaded[path][key]
                else:
                    fields[field] = shard_pool.take(path, key)
            expert.append(fields)
        expert = tuple(expert)
        arrays = [v for projection in expert for v in projection.values() if isinstance(v, mx.array)]
        if eager:
            mx.eval(*arrays)
        return expert

    return materialize


def _normalize_expert_quantization(candidate: dict[str, Any]) -> dict[str, Any]:
    mode = str(candidate.get("mode", "affine"))
    bits = int(candidate.get("bits", 0))
    group_size = int(candidate.get("group_size", 0))
    if mode != "affine" or bits not in {2, 3, 4, 5, 6, 8} or \
            group_size not in {32, 64, 128}:
        raise ValueError(
            "MLX expert cache supports affine 2/3/4/5/6/8-bit weights "
            "with group_size 32, 64, or 128"
        )
    return {"mode": mode, "bits": bits, "group_size": group_size}


def _expert_quantization(config: dict[str, Any]) -> dict[str, Any] | None:
    quantization = config.get("freetoken_expert_quantization")
    if quantization is None:
        quantization = config.get("quantization")
    if quantization is None:
        return None

    normalized = _normalize_expert_quantization(quantization)
    overrides = quantization.get("projections")
    if overrides is not None:
        if not isinstance(overrides, dict) or not set(overrides) <= {
            "up_proj", "gate_proj", "down_proj",
        }:
            raise ValueError("invalid expert projection quantization overrides")
        if not all(isinstance(override, dict) for override in overrides.values()):
            raise ValueError("invalid expert projection quantization overrides")
        normalized["projections"] = {
            name: _normalize_expert_quantization(normalized | override)
            for name, override in overrides.items()
        }
    return normalized


def _projection_quantization(
    quantization: dict[str, Any], projection: str,
) -> dict[str, Any]:
    return quantization.get("projections", {}).get(
        projection,
        {name: quantization[name] for name in ("mode", "bits", "group_size")},
    )


def _resolve_shard_cache_size(
    requested: int | None, *, quantized_experts: bool, num_shards: int,
) -> int:
    if requested is not None:
        return requested
    return min(8, num_shards) if quantized_experts else 1


def _shard_access_report(access: Any) -> dict[str, Any]:
    if isinstance(access, _ShardPool):
        return {
            "strategy": "mlx_mapping_lru",
            "capacity": access.capacity,
            "hits": access.hits,
            "opens": access.opens,
        }
    return {"strategy": "safetensors_pread", "capacity": 0}


def _resolve_cache_policy(
    requested: str, *, profile: str, quantized_experts: bool,
) -> str:
    if requested not in {"auto", "lru", "slru"}:
        raise ValueError("MLX expert cache policy must be auto, lru, or slru")
    if requested != "auto":
        return requested
    return "slru" if profile == "performance" and quantized_experts else "lru"


def _resolve_profile_options(
    *,
    profile: str,
    eval_interval: int,
    grouped_gemv: bool | None,
    async_overlap: bool | None,
) -> tuple[int, bool, bool]:
    """Resolve the two MLX profiles without mutating the parsed arguments."""

    if profile not in {"stable", "performance"}:
        raise ValueError("MLX profile must be stable or performance")
    if eval_interval < 1:
        raise ValueError("eval interval must be at least 1")
    performance = profile == "performance"
    return (
        8 if performance else eval_interval,
        performance if grouped_gemv is None else grouped_gemv,
        performance if async_overlap is None else async_overlap,
    )


def _add_mlx_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the MLX runtime options shared by generate and serve."""

    parser.add_argument("--model", required=True, help="local model snapshot path")
    parser.add_argument("--moe-cache-size", type=int, default=4)
    parser.add_argument(
        "--memory-limit-gb", type=float,
        help="MLX working-set limit; default is 90%% of the device recommendation",
    )
    parser.add_argument(
        "--system-headroom-gb", type=float, default=2.0,
        help="memory reserved for macOS and other processes in auto mode (default: 2)",
    )
    parser.add_argument(
        "--allocator-cache-mb", type=int, default=256,
        help="maximum MLX free-buffer cache (default: 256 MiB)",
    )
    parser.add_argument(
        "--shard-cache-size", type=int,
        help="parsed shard mappings; auto keeps quantized shards, one for BF16",
    )
    parser.add_argument(
        "--eval-interval", type=int, default=1,
        help="experimental number of MoE layers per MLX graph evaluation",
    )
    parser.add_argument(
        "--profile", choices=("stable", "performance"), default="stable",
        help=(
            "stable minimizes memory; performance is an experimental larger-cache/eval "
            "preset and may be slower for JANG checkpoints"
        ),
    )
    parser.add_argument(
        "--cache-policy", choices=("auto", "lru", "slru"), default="auto",
        help="expert eviction policy (default: auto)",
    )
    parser.add_argument("--quiet-cache", action="store_true")
    parser.add_argument(
        "--detailed-timing", action="store_true",
        help="report lightweight MLX expert-path timings without adding synchronization",
    )
    parser.add_argument(
        "--grouped-gemv", action=argparse.BooleanOptionalAction, default=None,
        help="MLX-template top-4 BF16 grouped GEMV (default: performance profile)",
    )
    parser.add_argument(
        "--async-overlap", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "overlap shared expert compute and cache misses "
            "(default: performance profile)"
        ),
    )


def _expert_cache_fraction(*, profile: str, quantized_experts: bool) -> float:
    if quantized_experts:
        return 0.40
    # BF16 experts are much larger, so the former 20% cap left several safe
    # GiB unused in the performance profile and caused avoidable checkpoint
    # page-ins. The residency budget still subtracts dense/runtime/draft bytes
    # and current system headroom before this fraction is applied.
    return 0.50 if profile == "performance" else 0.20


def _expert_storage_bytes(
    hidden_size: int, intermediate_size: int,
    quantization: dict[str, Any] | None,
) -> int:
    if quantization is None:
        return 3 * hidden_size * intermediate_size * 2
    total = 0
    for projection in ("up_proj", "gate_proj", "down_proj"):
        output_size, input_size = (
            (hidden_size, intermediate_size)
            if projection == "down_proj"
            else (intermediate_size, hidden_size)
        )
        projection_quantization = _projection_quantization(
            quantization, projection,
        )
        # MLX packs each input row into uint32 words. Scales and biases use
        # one two-byte value each per affine group. Account for row rounding.
        packed_columns = (
            input_size * projection_quantization["bits"] + 31
        ) // 32
        groups = (
            input_size + projection_quantization["group_size"] - 1
        ) // projection_quantization["group_size"]
        total += output_size * (packed_columns * 4 + groups * 4)
    return total


def _max_expert_storage_bytes(config: dict[str, Any]) -> int:
    geometry = _model_geometry(config)
    hidden_size = int(geometry["hidden_size"])
    intermediate_size = int(geometry["moe_intermediate_size"])
    return _expert_storage_bytes(
        hidden_size, intermediate_size, _expert_quantization(config),
    )


def _expert_working_set_bytes(
    config: dict[str, Any],
    *,
    eval_interval: int = 1,
    expert_bytes: int | None = None,
) -> tuple[int, int, int]:
    """Return expert bytes, router top-k, and a safe forward/load working set."""

    geometry = _model_geometry(config)
    top_k = int(geometry.get("num_experts_per_tok", 0))
    if top_k < 1:
        raise ValueError("model config requires num_experts_per_tok >= 1")
    if eval_interval < 1:
        raise ValueError("eval interval must be at least 1")
    if expert_bytes is None:
        expert_bytes = _max_expert_storage_bytes(config)
    if expert_bytes < 1:
        raise ValueError("expert storage bytes must be positive")
    # Every unevaluated MoE layer can retain a complete routed top-k graph.
    # Keep one additional cache slot so the next expert can materialize before
    # the oldest resident entry is evicted.
    graph_slots = eval_interval * top_k
    return expert_bytes, top_k, (graph_slots + 1) * expert_bytes


def _safe_expert_cache_slots(
    cache_budget: int,
    expert_bytes: int,
    top_k: int,
    maximum_slots: int,
    *,
    eval_interval: int = 1,
) -> int:
    """Reserve every lazy graph expert outside the resident cache."""

    graph_slots = eval_interval * top_k
    working_set = (graph_slots + 1) * expert_bytes
    if cache_budget < working_set:
        raise RuntimeError(
            "insufficient expert cache budget for the routed multi-layer graph "
            "working set and one materialization slot"
        )
    return min(
        maximum_slots,
        max(1, cache_budget // expert_bytes - graph_slots),
    )


def _expected_projection_shapes(
    hidden_size: int,
    intermediate_size: int,
    projection: str,
    quantization: dict[str, Any] | None,
) -> dict[str, tuple[int, int]]:
    output_size, input_size = (
        (hidden_size, intermediate_size)
        if projection == "down_proj"
        else (intermediate_size, hidden_size)
    )
    if quantization is None:
        return {"weight": (output_size, input_size)}
    projection_quantization = _projection_quantization(
        quantization, projection,
    )
    packed_columns = (
        input_size * projection_quantization["bits"] + 31
    ) // 32
    groups = (
        input_size + projection_quantization["group_size"] - 1
    ) // projection_quantization["group_size"]
    return {
        "weight": (output_size, packed_columns),
        "scales": (output_size, groups),
        "biases": (output_size, groups),
    }


def _validate_draft_tokenizer(tokenizer, draft_tokenizer) -> None:
    """Reject draft models whose token IDs cannot be compared to the target."""
    target_vocab = tokenizer.get_vocab()
    draft_vocab = draft_tokenizer.get_vocab()
    if target_vocab != draft_vocab:
        raise ValueError("draft model tokenizer vocabulary does not match the target")
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if getattr(tokenizer, name, None) != getattr(draft_tokenizer, name, None):
            raise ValueError(f"draft model tokenizer {name} does not match the target")


def _load_draft_model(path: str, tokenizer):
    from mlx_lm.utils import load

    try:
        draft_model, draft_tokenizer = load(path)
    except ValueError as exc:
        # Some older mlx-community Qwen1.5 conversions contain a separate,
        # quantized lm_head even though config.json still says it is tied. MLX
        # correctly rejects the orphan scale/bias arrays. Instantiate the head
        # declared by the checkpoint instead of ignoring those parameters.
        message = str(exc)
        if "lm_head.biases" not in message or "lm_head.scales" not in message:
            raise
        draft_model, draft_tokenizer = load(
            path, model_config={"tie_word_embeddings": False}
        )
    _validate_draft_tokenizer(tokenizer, draft_tokenizer)
    return draft_model


def _linear(mx, x, projection: dict[str, Any]):
    if "scales" in projection:
        y = mx.quantized_matmul(
            x,
            projection["weight"],
            projection["scales"],
            projection.get("biases"),
            transpose=True,
            group_size=projection["group_size"],
            bits=projection["bits"],
            mode=projection.get("mode", "affine"),
        )
    else:
        y = mx.matmul(x, projection["weight"].T)
    if "bias" in projection:
        y = y + projection["bias"]
    return y


def _make_grouped_gemv(mx, swiglu, hidden_size: int, intermediate_size: int):
    """Build a top-4 BF16 GEMV from MLX's installed Metal kernel template."""
    mlx_root = Path(mx.__file__).parent
    gemv_path = mlx_root / "include/mlx/backend/metal/kernels/gemv.h"
    if not gemv_path.is_file():
        raise RuntimeError(f"MLX GEMV template is unavailable: {gemv_path}")
    source = gemv_path.read_text()
    start = source.index("#define MLX_MTL_CONST")
    end = source.index("/// Vector matrix multiplication", start)
    header = source[start:end]
    # GEMVKernel::run is a kernel helper in MLX. Runtime custom kernels pass
    # these dimensions as compile-time constants, so remove entry-point buffer
    # annotations and their constant address-space references.
    header = header.replace("const constant int&", "const int")
    header = header.replace("const constant float&", "const float")
    header = re.sub(r"\s*\[\[buffer\(\d+\)\]\]", "", header)
    header = re.sub(r"\s*\[\[threadgroup\(\d+\)\]\]", "", header)

    up_grid = (intermediate_size + 15) // 16
    down_grid = (hidden_size + 15) // 16
    up_body = f"""
        using G = GEMVKernel<bfloat16_t, 4, 1, 1, 32, 4, 4, false>;
        const device bfloat16_t* matrix = gate0;
        uint expert = threadgroup_position_in_grid.z;
        if (expert == 1) matrix = up0;
        else if (expert == 2) matrix = gate1;
        else if (expert == 3) matrix = up1;
        else if (expert == 4) matrix = gate2;
        else if (expert == 5) matrix = up2;
        else if (expert == 6) matrix = gate3;
        else if (expert == 7) matrix = up3;
        device bfloat16_t* dst = output + expert * {intermediate_size};
        G::run(matrix, x, matrix, dst, {hidden_size}, {intermediate_size},
            {hidden_size}, 1.0f, 0.0f, 0, nullptr,
            threadgroup_position_in_grid, thread_position_in_threadgroup,
            simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
    """
    down_body = f"""
        using G = GEMVKernel<bfloat16_t, 4, 1, 1, 32, 4, 4, false>;
        uint expert = threadgroup_position_in_grid.z;
        const device bfloat16_t* matrix = down0;
        if (expert == 1) matrix = down1;
        else if (expert == 2) matrix = down2;
        else if (expert == 3) matrix = down3;
        const device bfloat16_t* vector = hidden + expert * {intermediate_size};
        device bfloat16_t* dst = output + expert * {hidden_size};
        G::run(matrix, vector, matrix, dst, {intermediate_size}, {hidden_size},
            {intermediate_size}, 1.0f, 0.0f, 0, nullptr,
            threadgroup_position_in_grid, thread_position_in_threadgroup,
            simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
    """
    gate_up = mx.fast.metal_kernel(
        name=f"freetoken_gate_up_4_{hidden_size}_{intermediate_size}",
        input_names=[
            "x", "gate0", "up0", "gate1", "up1",
            "gate2", "up2", "gate3", "up3",
        ],
        output_names=["output"], source=up_body, header=header,
    )
    down = mx.fast.metal_kernel(
        name=f"freetoken_down_4_{hidden_size}_{intermediate_size}",
        input_names=["hidden", "down0", "down1", "down2", "down3"],
        output_names=["output"], source=down_body, header=header,
    )

    def grouped(x, experts):
        if len(experts) != 4 or any(
            any(set(projection) != {"weight"} for projection in expert)
            for expert in experts
        ):
            raise ValueError("grouped GEMV requires four BF16 weight-only experts")
        inputs = [x]
        for up, gate, _ in experts:
            inputs.extend((gate["weight"], up["weight"]))
        projected = gate_up(
            inputs=inputs, grid=(up_grid * 32, 1, 8 * 4),
            threadgroup=(32, 1, 4),
            output_shapes=[(4, 2, intermediate_size)],
            output_dtypes=[mx.bfloat16],
        )[0]
        hidden = swiglu(projected[:, 0, :], projected[:, 1, :])
        output = down(
            inputs=[hidden, *(expert[2]["weight"] for expert in experts)],
            grid=(down_grid * 32, 1, 4 * 4), threadgroup=(32, 1, 4),
            output_shapes=[(4, hidden_size)], output_dtypes=[mx.bfloat16],
        )[0]
        return output.reshape(1, 1, 4, hidden_size)

    return grouped


def _make_cached_switch(
    mx, nn, swiglu, cache: MLXOffloadMoeCache, layer_id: int, memory_limit: int,
    eval_interval: int = 1,
    timing: dict[str, int] | None = None,
    grouped_gemv=None,
):
    class FreeTokenMLXSwitchGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self._layer_id = layer_id

        def __call__(self, x, indices, overlap=None):
            # Routing tensors are tiny (batch=1, top-k); this is the explicit
            # synchronization point before FreeToken admits selected experts.
            started = time.perf_counter_ns()
            routed = [int(v) for v in indices.reshape(-1).tolist()]
            if timing is not None:
                timing["route_sync_ns"] += time.perf_counter_ns() - started
                timing["layers"] += 1
            if overlap is not None:
                # The router dependency is now resolved. Submit the independent
                # shared expert before CPU-side cache admission so Metal compute
                # can overlap safetensors lookup/materialization on a miss.
                mx.async_eval(overlap)
            expert_ids = list(dict.fromkeys(routed))
            is_prefill = x.ndim == 3 and x.shape[-2] > 1
            route_positions_by_expert: dict[int, list[int]] = {}
            flat_x = None
            flat_output = None
            if is_prefill:
                for route_position, expert_id in enumerate(routed):
                    route_positions_by_expert.setdefault(expert_id, []).append(
                        route_position
                    )
                flat_x = x.reshape(-1, x.shape[-1])
                flat_output = mx.zeros(
                    (indices.size, x.shape[-1]), dtype=x.dtype,
                )
            if (
                grouped_gemv is not None
                and x.ndim == 3
                and x.shape[:2] == (1, 1)
                and x.dtype == mx.bfloat16
                and len(routed) == len(expert_ids) == 4
            ):
                started = time.perf_counter_ns()
                experts = cache.ensure_experts(self._layer_id, routed)
                if timing is not None:
                    timing["ensure_ns"] += time.perf_counter_ns() - started
                started = time.perf_counter_ns()
                output = grouped_gemv(x, experts)
                if timing is not None:
                    timing["graph_build_ns"] += time.perf_counter_ns() - started
                expert_ids = []
            else:
                output = None
            batch_size = max(1, int(indices.shape[-1]))
            for batch_start in range(0, len(expert_ids), batch_size):
                batch_ids = expert_ids[batch_start:batch_start + batch_size]
                started = time.perf_counter_ns()
                batch_experts = cache.ensure_experts(self._layer_id, batch_ids)
                if timing is not None:
                    timing["ensure_ns"] += time.perf_counter_ns() - started
                for expert_id, (up, gate, down) in zip(
                    batch_ids, batch_experts, strict=True,
                ):
                    started = time.perf_counter_ns()
                    expert_x = x
                    route_positions = None
                    if is_prefill:
                        route_positions = route_positions_by_expert[expert_id]
                        token_positions = [
                            position // indices.shape[-1]
                            for position in route_positions
                        ]
                        expert_x = mx.take(
                            flat_x,
                            mx.array(token_positions, dtype=mx.int32),
                            axis=0,
                        )
                    expert_y = swiglu(
                        _linear(mx, expert_x, gate),
                        _linear(mx, expert_x, up),
                    )
                    expert_y = _linear(mx, expert_y, down)
                    if is_prefill:
                        # Evaluate the compact selected-token output while this
                        # expert is current. The final scatter graph therefore
                        # retains expert outputs, never every prompt-routed weight.
                        mx.eval(expert_y)
                        route_indices = mx.array(route_positions, dtype=mx.int32)
                        flat_output = flat_output.at[route_indices].add(expert_y)
                    else:
                        mask = (indices == expert_id)[..., None]
                        routed_y = mx.where(mask, expert_y[..., None, :], 0)
                        output = routed_y if output is None else output + routed_y
                    if timing is not None:
                        timing["graph_build_ns"] += time.perf_counter_ns() - started
                    del up, gate, down
                # Assignment evaluates its right hand side before replacing the
                # old value. Release this batch explicitly so the next batched
                # materialization cannot overlap two complete top-k batches.
                del batch_experts
            if is_prefill:
                output = flat_output.reshape(*indices.shape, x.shape[-1])
            if output is None:
                raise RuntimeError("Qwen router selected no experts")
            # Bound the lazy graph to one MoE layer. Without this synchronization,
            # evicted expert weights remain referenced by the full 24-layer graph
            # until logits are evaluated and a 16 GiB machine eventually OOMs.
            if (self._layer_id + 1) % eval_interval == 0 or \
                    self._layer_id + 1 == cache.num_layers:
                started = time.perf_counter_ns()
                mx.eval(output)
                if timing is not None:
                    timing["explicit_eval_ns"] += time.perf_counter_ns() - started
                used = mx.get_active_memory() + mx.get_cache_memory()
                if used > int(memory_limit * 0.85):
                    # Preserve at least one decode top-k working set. Shrinking is
                    # monotonic for this run so repeated pressure cannot thrash.
                    cache.resize(max(1, cache.cache_size // 2))
                    mx.clear_cache()
            return output

    return FreeTokenMLXSwitchGLU()


def _make_overlapped_moe_block(mx, nn, original, switch):
    """Qwen MoE block with shared-expert/cache-materialization overlap."""

    class FreeTokenMLXOverlappedMoeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = original.num_experts
            self.top_k = original.top_k
            self.norm_topk_prob = getattr(original, "norm_topk_prob", False)
            self.gate = original.gate
            self.switch_mlp = switch
            self.shared_expert = original.shared_expert
            self.shared_expert_gate = original.shared_expert_gate

        def __call__(self, x):
            gates = mx.softmax(self.gate(x), axis=-1, precise=True)
            indices = mx.stop_gradient(mx.argpartition(
                -gates, kth=self.top_k - 1, axis=-1,
            )[..., :self.top_k])
            scores = mx.take_along_axis(gates, indices, axis=-1)
            if self.norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)

            shared = self.shared_expert(x)
            shared = mx.sigmoid(self.shared_expert_gate(x)) * shared
            output = self.switch_mlp(x, indices, overlap=shared)
            output = (output * scores[..., None]).sum(axis=-2)
            return output + shared

    return FreeTokenMLXOverlappedMoeBlock()


def _validate_dense_weight_keys(model, dense_weights: dict[str, Any]) -> None:
    from mlx.utils import tree_flatten

    expected = {name for name, _ in tree_flatten(model.parameters())}
    provided = set(dense_weights)
    missing = sorted(expected - provided)
    unexpected = sorted(provided - expected)
    if missing or unexpected:
        raise ValueError(
            "dense checkpoint does not match the selected MLX model: "
            f"missing={missing[:5]} unexpected={unexpected[:5]}"
        )


def _validated_jang_reader(
    model_path: Path,
    config: dict[str, Any],
    reader=None,
):
    """Return the one validated JANG owner for residency and loading."""

    model_path = model_path.resolve()
    if config.get("model_type") != "qwen3_5_moe":
        if reader is not None:
            raise ValueError("a JANG expert reader was supplied for a non-JANG model")
        return None

    from freetoken.mlx_models.qwen3_5_moe import JangExpertReader

    if reader is None:
        reader = JangExpertReader.from_model_path(model_path, config)
    elif not isinstance(reader, JangExpertReader):
        raise TypeError("expert_reader must be a validated JangExpertReader")
    elif reader.model_path != model_path:
        raise ValueError("JANG expert reader belongs to a different model path")

    geometry = _model_geometry(config)
    expected_layers = int(geometry["num_hidden_layers"])
    expected_experts = int(
        geometry.get("num_experts", geometry.get("num_local_experts", 0))
    )
    if reader.num_layers != expected_layers or reader.num_experts != expected_experts:
        raise ValueError("JANG expert reader geometry disagrees with model config")
    return reader


def _jang_expert_layout(reader) -> tuple[tuple[Any, ...], list[int], int]:
    """Derive sources, mixed-bit recipes, and storage from the reader only."""

    sources = tuple(
        reader.layer_source(layer_id) for layer_id in range(reader.num_layers)
    )
    bits = sorted({
        projection.recipe.bits
        for source in sources
        for projection in source.projections
    })
    if not sources or not bits:
        raise ValueError("JANG expert reader contains no expert geometry")
    expert_bytes = max(source.storage_bytes for source in sources)
    if expert_bytes < 1:
        raise ValueError("JANG expert reader reports empty expert rows")
    return sources, bits, expert_bytes


def load_model_with_freetoken_cache(
    model_path: str,
    cache_size: int,
    *,
    verbose: bool = True,
    memory_limit_gb: float | None = None,
    allocator_cache_mb: int = 256,
    shard_cache_size: int | None = None,
    eval_interval: int = 1,
    profile: str = "stable",
    detailed_timing: bool = False,
    grouped_gemv: bool = False,
    async_overlap: bool = False,
    cache_policy: str = "auto",
    expert_cache_budget_bytes: int | None = None,
    expert_reader=None,
):
    mx, nn, stream_generate, swiglu, load_tokenizer, load_config = _mlx_imports()
    model_path = Path(model_path).resolve()
    eval_interval, grouped_gemv, async_overlap = _resolve_profile_options(
        profile=profile,
        eval_interval=eval_interval,
        grouped_gemv=grouped_gemv,
        async_overlap=async_overlap,
    )
    device_info = mx.device_info()
    recommended = int(device_info["max_recommended_working_set_size"])
    total_memory = int(device_info["memory_size"])
    memory_limit = (
        int(memory_limit_gb * (1 << 30))
        if memory_limit_gb is not None
        else int(recommended * 0.90)
    )
    if memory_limit < (2 << 30) or memory_limit >= total_memory:
        raise ValueError("MLX memory limit must be at least 2 GiB and below physical memory")
    if allocator_cache_mb < 0:
        raise ValueError("MLX allocator cache limit cannot be negative")
    if shard_cache_size is not None and shard_cache_size < 0:
        raise ValueError("shard cache size cannot be negative")
    mx.set_memory_limit(memory_limit)
    mx.set_cache_limit(allocator_cache_mb << 20)
    mx.reset_peak_memory()
    config = load_config(model_path)
    model_type = str(config.get("model_type"))
    geometry = _model_geometry(config)
    expert_reader = _validated_jang_reader(model_path, config, expert_reader)
    jang_layout = (
        _jang_expert_layout(expert_reader) if expert_reader is not None else None
    )
    Model, ModelArgs = _model_classes(model_type)
    model = Model(ModelArgs.from_dict(config))
    expert_quantization = _expert_quantization(config)
    if jang_layout is not None:
        _, bits, _ = jang_layout
        expert_quantization = {
            "mode": "affine",
            "group_size": 64,
            "bits": bits,
            "scope": "module_path",
        }
    cache_policy = _resolve_cache_policy(
        cache_policy, profile=profile,
        quantized_experts=expert_quantization is not None,
    )
    global_quantization = config.get("quantization")
    dense_quantization = (
        _expert_quantization({"quantization": global_quantization})
        if global_quantization is not None else None
    )
    num_experts = int(
        geometry.get("num_experts", geometry.get("num_local_experts", 0))
    )
    num_layers = int(geometry["num_hidden_layers"])
    hidden_size = int(geometry["hidden_size"])
    intermediate_size = int(geometry["moe_intermediate_size"])

    weight_files = sorted(glob.glob(str(model_path / "model*.safetensors")))
    if not weight_files:
        raise FileNotFoundError(f"no model safetensors found in {model_path}")
    dense_weights = {}
    materialize_expert = None
    shard_access = None

    if model_type == "qwen3_5_moe":
        if expert_reader is None or jang_layout is None:
            raise RuntimeError("validated JANG expert reader was not configured")
        sources, bits, _ = jang_layout
        materialize_expert = expert_reader.materialize
        shard_access = expert_reader
        bank_format = "mlx_jang_affine_mixed" if len(bits) > 1 else f"mlx_affine{bits[0]}"
        for weight_file in weight_files:
            mapping = mx.load(weight_file)
            for name, value in mapping.items():
                if not _is_expert_tensor(name):
                    dense_weights[name] = value
            value = None
            mapping = None
        if hasattr(model, "sanitize"):
            dense_weights = model.sanitize(dense_weights)
    else:
        # Keep raw per-expert tensors independent. mlx-lm's normal sanitize()
        # stacks every expert in a layer, which defeats row-level offload.
        rows: list[list[dict[str, dict[str, Any]]]] = [
            [dict() for _ in range(num_experts)] for _ in range(num_layers)
        ]
        for weight_file in weight_files:
            for name, value in mx.load(weight_file).items():
                match = EXPERT_WEIGHT_RE.match(name)
                if match is None:
                    dense_weights[name] = value
                    continue
                layer_id, expert_id = int(match.group(1)), int(match.group(2))
                projection, field = match.group(3), match.group(4)
                expected_shapes = _expected_projection_shapes(
                    hidden_size, intermediate_size, projection,
                    expert_quantization,
                )
                expected_shape = expected_shapes.get(field)
                if expected_shape is None or tuple(value.shape) != expected_shape:
                    raise ValueError(
                        "expert tensor shape does not match quantization metadata: "
                        f"{name} expected={expected_shape} actual={tuple(value.shape)}"
                    )
                if expert_quantization is None:
                    if value.dtype != mx.bfloat16:
                        raise ValueError(f"BF16 expert tensor has wrong dtype: {name}")
                elif field == "weight" and value.dtype != mx.uint32:
                    raise ValueError(f"packed expert weight has wrong dtype: {name}")
                elif field != "weight" and value.dtype not in {
                    mx.bfloat16, mx.float16, mx.float32,
                }:
                    raise ValueError(
                        f"expert quantization metadata has wrong dtype: {name}"
                    )
                rows[layer_id][expert_id].setdefault(projection, {})[field] = (
                    weight_file, name
                )

        sources_list = []
        for layer_id, layer_rows in enumerate(rows):
            packed_rows = []
            for expert_id, row in enumerate(layer_rows):
                missing = {"up_proj", "gate_proj", "down_proj"} - row.keys()
                if missing:
                    raise ValueError(
                        f"expert bank missing layer={layer_id} expert={expert_id}: "
                        f"{sorted(missing)}"
                    )
                projections = []
                for name in ("up_proj", "gate_proj", "down_proj"):
                    projection = dict(row[name])
                    is_quantized = "scales" in projection or "biases" in projection
                    if is_quantized != (expert_quantization is not None):
                        raise ValueError(
                            f"inconsistent MLX expert quantization at layer={layer_id} "
                            f"expert={expert_id} projection={name}"
                        )
                    if is_quantized:
                        if not {"weight", "scales", "biases"} <= projection.keys():
                            raise ValueError(
                                "quantized expert projection is incomplete: "
                                f"layer={layer_id} expert={expert_id} projection={name}"
                            )
                        projection.update(_projection_quantization(
                            expert_quantization, name,
                        ))
                    projections.append(projection)
                packed_rows.append(tuple(projections))
            sources_list.append(_LayerExpertSource(tuple(packed_rows)))
        sources = tuple(sources_list)
        bank_format = "bf16"
        if expert_quantization is not None:
            bank_format = (
                "mlx_affine_mixed"
                if expert_quantization.get("projections")
                else f"mlx_affine{expert_quantization['bits']}"
            )

    if global_quantization is not None:
        if model_type == "qwen3_5_moe":
            def dense_predicate(path, module):
                if ".mlp.switch_mlp." in path:
                    return False
                override = global_quantization.get(path)
                if override is not None:
                    if not isinstance(override, dict):
                        raise ValueError(f"invalid dense quantization recipe for {path}")
                    return override
                return f"{path}.scales" in dense_weights

            predicate = dense_predicate
        else:
            predicate = lambda path, module: f"{path}.scales" in dense_weights
        nn.quantize(
            model,
            group_size=dense_quantization["group_size"],
            bits=dense_quantization["bits"],
            mode=dense_quantization["mode"],
            class_predicate=predicate,
        )

    banks = ExpertBanks(bank_format, {"experts": tuple(sources)})
    log = (lambda message: print(message, file=sys.stderr, flush=True)) if verbose else None
    reader_expert_bytes = jang_layout[2] if jang_layout is not None else None
    expert_bytes, top_k, expert_working_set_bytes = _expert_working_set_bytes(
        config,
        eval_interval=eval_interval,
        expert_bytes=reader_expert_bytes,
    )
    cache_fraction = _expert_cache_fraction(
        profile=profile, quantized_experts=expert_quantization is not None,
    )
    cache_budget = (
        expert_cache_budget_bytes
        if expert_cache_budget_bytes is not None
        else int(memory_limit * cache_fraction)
    )
    if cache_budget < 0:
        raise ValueError("expert cache budget cannot be negative")
    safe_slots = _safe_expert_cache_slots(
        cache_budget,
        expert_bytes,
        top_k,
        num_layers * num_experts,
        eval_interval=eval_interval,
    )
    if profile == "performance":
        cache_size = safe_slots
    if cache_size > safe_slots:
        if log is not None:
            log(
                f"expert_cache event=clamp requested={cache_size} effective={safe_slots} "
                f"reason=memory_budget"
            )
        cache_size = safe_slots
    timing = ({name: 0 for name in (
        "shard_open_ns", "route_sync_ns", "ensure_ns", "graph_build_ns",
        "explicit_eval_ns", "layers",
    )} if detailed_timing else None)
    # Quantized checkpoints have three tensors per projection and parsing their
    # large shard mappings repeatedly dominates decode. Retain all mappings (up
    # to eight) while consumed expert arrays are still removed individually, so
    # LRU eviction continues to release evaluated weights.
    if shard_access is None:
        shard_cache_size = _resolve_shard_cache_size(
            shard_cache_size,
            quantized_experts=expert_quantization is not None,
            num_shards=len(weight_files),
        )
        shard_access = _ShardPool(mx, shard_cache_size, timing)
        materialize_expert = _make_materializer(
            mx, shard_access, eager=profile != "performance",
        )
    elif shard_cache_size not in {None, 0}:
        raise ValueError("JANG pread reader does not use --shard-cache-size")
    if materialize_expert is None:
        raise RuntimeError("MLX expert materializer was not configured")
    cache = MLXOffloadMoeCache(
        banks, num_experts, cache_size,
        materialize_expert,
        materialize_many=getattr(shard_access, "materialize_many", None),
        eviction_policy=cache_policy,
        log=log,
    )
    if grouped_gemv and expert_quantization is not None and log is not None:
        log("expert_compute event=fallback backend=quantized_matmul reason=packed_weights")
    grouped_expert = (
        _make_grouped_gemv(
            mx, swiglu, hidden_size, intermediate_size,
        ) if grouped_gemv and expert_quantization is None else None
    )
    for layer_id, layer in enumerate(model.layers):
        if getattr(getattr(layer, "mlp", None), "switch_mlp", None) is None:
            raise ValueError(f"Qwen2-MoE layer {layer_id} has no switch_mlp expert bank")
        # Detach the stacked expert modules from the model parameter tree. Dense
        # weights are evaluated normally; expert rows are evaluated only on miss.
        switch = _make_cached_switch(
            mx, nn, swiglu, cache, layer_id, memory_limit, eval_interval,
            timing=timing,
            grouped_gemv=grouped_expert,
        )
        if async_overlap:
            layer.mlp = _make_overlapped_moe_block(mx, nn, layer.mlp, switch)
        else:
            layer.mlp.switch_mlp = switch
    _validate_dense_weight_keys(model, dense_weights)
    model.load_weights(list(dense_weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    tokenizer = load_tokenizer(model_path, eos_token_ids=config.get("eos_token_id"))
    backend_info = {
        "grouped_gemv": grouped_expert is not None,
        "cache_policy": cache_policy,
        "expert_quantization": expert_quantization,
        "expert_bytes": expert_bytes,
        "expert_top_k": top_k,
        "expert_working_set_bytes": expert_working_set_bytes,
        "eval_interval": eval_interval,
        "timing": timing,
    }
    return (
        mx, stream_generate, model, tokenizer, cache, memory_limit, shard_access,
        backend_info,
    )


def _resolve_model_path(model: str, *, allow_download: bool = False) -> Path:
    path = Path(model).expanduser()
    if path.exists():
        return path.resolve()
    if not allow_download:
        raise FileNotFoundError(
            f"local model path does not exist: {model}; pass --allow-download "
            "to resolve a Hugging Face model id"
        )
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        model,
        allow_patterns=[
            "*.json", "*.jinja", "*.model", "*.py", "*.safetensors",
            "*.tiktoken", "*.txt",
        ],
    ))


def _memory_pressure_available(total_memory: int) -> int | None:
    """Return macOS's reclaimable-memory estimate without adding a dependency."""
    try:
        result = subprocess.run(
            ["memory_pressure", "-Q"], check=True, capture_output=True,
            text=True, timeout=2,
        )
        match = re.search(r"free percentage:\s*(\d+)%", result.stdout)
        if match is not None:
            return total_memory * int(match.group(1)) // 100
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _checkpoint_storage(model_path: Path) -> tuple[int, int]:
    """Return checkpoint and non-expert payload bytes from safetensors headers."""
    files = list(model_path.glob("model*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no model safetensors found in {model_path}")
    checkpoint_bytes = sum(path.stat().st_size for path in files)
    dense_bytes = 0
    for path in files:
        with path.open("rb") as stream:
            raw_length = stream.read(8)
            if len(raw_length) != 8:
                raise ValueError(f"invalid safetensors header in {path}")
            header_length = int.from_bytes(raw_length, "little")
            if header_length <= 0 or header_length > path.stat().st_size - 8:
                raise ValueError(f"invalid safetensors header length in {path}")
            header = json.loads(stream.read(header_length))
        for name, metadata in header.items():
            if name == "__metadata__" or _is_expert_tensor(name):
                continue
            start, end = metadata["data_offsets"]
            dense_bytes += int(end) - int(start)
    return checkpoint_bytes, dense_bytes


def _select_residency(
    args,
    model_path: Path,
    draft_path: Path | None,
    mx,
    *,
    expert_reader=None,
):
    config = json.loads((model_path / "config.json").read_text())
    expert_reader = _validated_jang_reader(model_path, config, expert_reader)
    jang_layout = (
        _jang_expert_layout(expert_reader) if expert_reader is not None else None
    )
    eval_interval, _, _ = _resolve_profile_options(
        profile=getattr(args, "profile", "stable"),
        eval_interval=getattr(args, "eval_interval", 1),
        grouped_gemv=getattr(args, "grouped_gemv", None),
        async_overlap=getattr(args, "async_overlap", None),
    )
    device_info = mx.device_info()
    recommended = int(device_info["max_recommended_working_set_size"])
    total_memory = int(device_info["memory_size"])
    memory_limit = (
        int(args.memory_limit_gb * (1 << 30))
        if args.memory_limit_gb is not None else int(recommended * 0.90)
    )
    if memory_limit < (2 << 30) or memory_limit >= total_memory:
        raise ValueError("MLX memory limit must be at least 2 GiB and below physical memory")
    headroom = int(args.system_headroom_gb * (1 << 30))
    if headroom < 0 or headroom >= total_memory:
        raise ValueError("system headroom must be non-negative and below physical memory")
    weight_bytes, dense_bytes = _checkpoint_storage(model_path)
    draft_bytes = (
        sum(path.stat().st_size for path in draft_path.glob("model*.safetensors"))
        if draft_path is not None else 0
    )
    if draft_path is not None and draft_bytes == 0:
        raise FileNotFoundError(f"no draft-model safetensors found in {draft_path}")
    # Measured resident MLX peaks track checkpoint bytes closely. Add 5% for
    # packing/alignment plus 512 MiB for prompt/KV/runtime allocations.
    estimated_peak = int((weight_bytes + draft_bytes) * 1.05) + (512 << 20)
    pressure_available = _memory_pressure_available(total_memory)
    budgets = {
        "mlx_working_set": memory_limit,
        "physical_headroom": total_memory - headroom,
    }
    if pressure_available is not None:
        budgets["current_pressure"] = max(0, pressure_available - headroom)

    mixed_experts = (
        config.get("freetoken_expert_quantization") is not None
        or (jang_layout is not None and len(jang_layout[1]) > 1)
    )
    if args.residency == "resident" and mixed_experts:
        raise ValueError(
            "mixed expert checkpoints require --residency offload or auto"
        )
    if args.residency != "auto":
        selected = args.residency
        reason = "forced_by_user"
    elif mixed_experts:
        selected = "offload"
        reason = "mixed_expert_checkpoint_requires_freetoken"
    else:
        failed = next(
            (name for name, budget in budgets.items() if estimated_peak > budget),
            None,
        )
        selected = "offload" if failed is not None else "resident"
        reason = f"estimated_peak_exceeds_{failed}" if failed else "resident_is_safe"

    # A speculative draft remains fully resident even while the target experts
    # are offloaded. Reserve its checkpoint plus packing/runtime overhead from
    # both the process budget and the expert-cache allowance. This prevents the
    # target cache from filling memory that the draft needs later in generation.
    offload_total_budget = min(budgets.values())
    draft_reserve = (
        int(draft_bytes * 1.10) + (256 << 20) if draft_bytes else 0
    )
    # Dense/shared tensors remain resident on the FreeToken path. Safetensors
    # headers let us account for them precisely without mapping model payloads.
    offload_base_reserve = int(dense_bytes * 1.10) + (512 << 20)
    offload_model_budget = max(0, offload_total_budget - draft_reserve)
    quantized_experts = (
        mixed_experts or config.get("quantization") is not None
    )
    cache_fraction = _expert_cache_fraction(
        profile=getattr(args, "profile", "stable"),
        quantized_experts=quantized_experts,
    )
    expert_cache_budget = max(
        0,
        min(
            int(offload_total_budget * cache_fraction),
            offload_total_budget - offload_base_reserve - draft_reserve,
        ),
    )
    reader_expert_bytes = jang_layout[2] if jang_layout is not None else None
    _, expert_top_k, expert_working_set_bytes = _expert_working_set_bytes(
        config,
        eval_interval=eval_interval,
        expert_bytes=reader_expert_bytes,
    )
    if selected == "offload" and expert_cache_budget < expert_working_set_bytes:
        raise RuntimeError(
            "insufficient safe memory for FreeToken offload after reserving "
            "dense weights, runtime, system headroom, the routed top-k expert "
            "working set, and the speculative draft; "
            "close memory-heavy applications, remove --draft-model, or lower "
            "--system-headroom-gb"
        )
    return {
        "requested": args.residency,
        "selected": selected,
        "reason": reason,
        "checkpoint_bytes": weight_bytes,
        "dense_checkpoint_bytes": dense_bytes,
        "draft_checkpoint_bytes": draft_bytes,
        "estimated_resident_peak_bytes": estimated_peak,
        "memory_limit_bytes": memory_limit,
        "system_headroom_bytes": headroom,
        "pressure_available_bytes": pressure_available,
        "resident_budgets": budgets,
        "offload_total_budget_bytes": offload_total_budget,
        "offload_draft_reserve_bytes": draft_reserve,
        "offload_base_reserve_bytes": offload_base_reserve,
        "offload_model_budget_bytes": offload_model_budget,
        "offload_expert_cache_budget_bytes": expert_cache_budget,
        "offload_expert_top_k": expert_top_k,
        "offload_expert_working_set_bytes": expert_working_set_bytes,
        "offload_eval_interval": eval_interval,
    }


def _generate(mx, stream_generate, model, tokenizer, draft_model, args):
    prompt = args.prompt
    if not args.raw_prompt and getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
    started = time.perf_counter()
    generated = 0
    accepted_draft_tokens = 0
    generation_options = (
        {"draft_model": draft_model, "num_draft_tokens": args.num_draft_tokens}
        if draft_model is not None else {}
    )
    for response in stream_generate(
        model, tokenizer, prompt, max_tokens=args.max_tokens,
        **generation_options,
    ):
        print(response.text, end="", flush=True)
        generated = response.generation_tokens
        accepted_draft_tokens += int(response.from_draft)
    mx.synchronize()
    print()
    return {
        "generated_tokens": generated,
        "elapsed_seconds": time.perf_counter() - started,
        "speculative": {
            "enabled": draft_model is not None,
            "draft_model": args.draft_model,
            "num_draft_tokens": args.num_draft_tokens if draft_model is not None else 0,
            "accepted_tokens": accepted_draft_tokens,
            "draft_output_fraction": (
                accepted_draft_tokens / generated if generated else 0.0
            ),
        },
    }


def _run_resident(args, model_path: Path, draft_path: Path | None, decision, mx,
                  stream_generate) -> int:
    from mlx_lm.utils import load

    mx.set_memory_limit(decision["memory_limit_bytes"])
    mx.set_cache_limit(args.allocator_cache_mb << 20)
    mx.reset_peak_memory()
    model, tokenizer = load(str(model_path))
    draft_model = (
        _load_draft_model(str(draft_path), tokenizer)
        if draft_path is not None else None
    )
    generation = _generate(
        mx, stream_generate, model, tokenizer, draft_model, args,
    )
    config = json.loads((model_path / "config.json").read_text())
    report = {
        "backend": "mlx",
        "model_type": config.get("model_type"),
        "profile": args.profile,
        "residency": decision,
        "expert_quantization": config.get("quantization"),
        "expert_cache": None,
        "shard_cache": None,
        "grouped_gemv": "mlx_native",
        "async_overlap": False,
        "memory": {
            "limit_bytes": decision["memory_limit_bytes"],
            "active_bytes": mx.get_active_memory(),
            "allocator_cache_bytes": mx.get_cache_memory(),
            "peak_bytes": mx.get_peak_memory(),
        },
    } | generation
    print(json.dumps(report, sort_keys=True))
    return 0


def run(args: argparse.Namespace) -> int:
    if args.batch_size != 1:
        raise ValueError("the first MLX backend supports only --batch-size 1")
    mx, _, stream_generate, _, _, _ = _mlx_imports()
    model_path = _resolve_model_path(args.model, allow_download=args.allow_download)
    draft_path = (
        _resolve_model_path(args.draft_model, allow_download=args.allow_download)
        if args.draft_model is not None else None
    )
    config = json.loads((model_path / "config.json").read_text())
    expert_reader = _validated_jang_reader(model_path, config)
    decision = _select_residency(
        args,
        model_path,
        draft_path,
        mx,
        expert_reader=expert_reader,
    )
    print(
        f"mlx_residency selected={decision['selected']} reason={decision['reason']} "
        f"estimated_peak={decision['estimated_resident_peak_bytes']}",
        file=sys.stderr, flush=True,
    )
    if decision["selected"] == "resident":
        return _run_resident(
            args, model_path, draft_path, decision, mx, stream_generate,
        )
    eval_interval, grouped_gemv, async_overlap = _resolve_profile_options(
        profile=args.profile,
        eval_interval=args.eval_interval,
        grouped_gemv=args.grouped_gemv,
        async_overlap=args.async_overlap,
    )
    expert_cache_budget = decision["offload_expert_cache_budget_bytes"]
    if args.expert_cache_budget_gb is not None:
        requested_budget = int(args.expert_cache_budget_gb * (1 << 30))
        decision["offload_expert_cache_policy_budget_bytes"] = expert_cache_budget
        decision["offload_expert_cache_requested_bytes"] = requested_budget
        expert_cache_budget = min(expert_cache_budget, requested_budget)
        decision["offload_expert_cache_budget_bytes"] = expert_cache_budget
    (mx, stream_generate, model, tokenizer, cache,
     memory_limit, shard_access, backend_info) = load_model_with_freetoken_cache(
        str(model_path),
        args.moe_cache_size,
        verbose=not args.quiet_cache,
        memory_limit_gb=args.memory_limit_gb,
        allocator_cache_mb=args.allocator_cache_mb,
        shard_cache_size=args.shard_cache_size,
        eval_interval=eval_interval,
        profile=args.profile,
        detailed_timing=args.detailed_timing,
        grouped_gemv=grouped_gemv,
        async_overlap=async_overlap,
        cache_policy=args.cache_policy,
        expert_cache_budget_bytes=expert_cache_budget,
        expert_reader=expert_reader,
    )
    draft_model = None
    if draft_path is not None:
        draft_model = _load_draft_model(str(draft_path), tokenizer)
    generation = _generate(
        mx, stream_generate, model, tokenizer, draft_model, args,
    )
    report = {
        "backend": "mlx",
        "model_type": model.model_type,
        "profile": args.profile,
        "residency": decision,
        "grouped_gemv": backend_info["grouped_gemv"],
        "async_overlap": async_overlap,
        "cache_policy": backend_info["cache_policy"],
        "expert_quantization": backend_info["expert_quantization"],
        "expert_cache": cache.stats(),
        "memory": {
            "limit_bytes": memory_limit,
            "active_bytes": mx.get_active_memory(),
            "allocator_cache_bytes": mx.get_cache_memory(),
            "peak_bytes": mx.get_peak_memory(),
        },
        "shard_cache": _shard_access_report(shard_access),
    } | generation
    timing = backend_info.get("timing") or getattr(shard_access, "timing", None)
    if timing is not None:
        report["timing"] = {
            key.removesuffix("_ns") + "_ms": round(value / 1_000_000, 3)
            for key, value in timing.items() if key.endswith("_ns")
        } | {"layers": timing["layers"]}
    print(json.dumps(report, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ft generate")
    _add_mlx_runtime_arguments(parser)
    parser.add_argument(
        "--allow-download", action="store_true",
        help="explicitly allow resolving non-local Hugging Face model ids",
    )
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--residency", choices=("auto", "resident", "offload"), default="auto",
        help="auto uses native MLX only when full residency is safe (default: auto)",
    )
    parser.add_argument(
        "--expert-cache-budget-gb", type=float,
        help=(
            "cap expert-cache bytes for controlled Pareto measurements; "
            "the runtime still clamps this to its safe memory budget"
        ),
    )
    parser.add_argument(
        "--raw-prompt", action="store_true",
        help="do not apply the tokenizer chat template (lowest-memory smoke test)",
    )
    parser.add_argument(
        "--draft-model",
        help="compatible small MLX model used for speculative decoding",
    )
    parser.add_argument(
        "--num-draft-tokens", type=int, default=2,
        help="speculative tokens proposed per target verification step (default: 2)",
    )
    return parser


def _is_mlx_memory_error(message: str) -> bool:
    normalized = message.casefold()
    return any(marker in normalized for marker in (
        "insufficient memory",
        "out of memory",
        "memory limit",
        "cannot allocate memory",
        "failed to allocate",
    ))


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be at least 1")
    if args.moe_cache_size < 1:
        raise ValueError("--moe-cache-size must be at least 1")
    if args.expert_cache_budget_gb is not None and args.expert_cache_budget_gb <= 0:
        raise ValueError("--expert-cache-budget-gb must be positive")
    if args.num_draft_tokens < 1:
        raise ValueError("--num-draft-tokens must be at least 1")
    try:
        return run(args)
    except RuntimeError as exc:
        message = str(exc)
        if not _is_mlx_memory_error(message):
            raise
        print(
            "FreeToken MLX stopped before exhausting system memory. "
            "Retry with --residency offload, a shorter/raw prompt, a smaller "
            "--moe-cache-size, or a lower --memory-limit-gb; if enabled, omit "
            "--draft-model to release its memory.\n"
            f"MLX error: {message}",
            file=sys.stderr,
        )
        return 1


__all__ = ["load_model_with_freetoken_cache", "main"]
