"""Local, row-addressed JANG expert weights for Qwen3.5 MoE on MLX."""

from __future__ import annotations

import json
import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import mlx.core as mx
import numpy as np
from safetensors import safe_open


_INDEX_NAME = "model.safetensors.index.json"
_TENSOR_PREFIX = "language_model.model.layers.{layer}.mlp.switch_mlp.{projection}"
_PROJECTION_ORDER = ("up_proj", "gate_proj", "down_proj")
_FIELDS = ("weight", "scales", "biases")
_DTYPE_BYTES = {"U32": 4, "BF16": 2}
_MLX_DTYPES = {"U32": mx.uint32, "BF16": mx.bfloat16}
_MAX_HEADER_BYTES = 100 << 20


@dataclass(frozen=True)
class JangQuantizationRecipe:
    mode: str
    bits: int
    group_size: int


@dataclass(frozen=True)
class _ShardRef:
    path: Path
    identity: tuple[int, int, int, int]


@dataclass(frozen=True)
class _TensorRef:
    shard: _ShardRef
    name: str
    shape: tuple[int, ...]
    dtype: str
    data_offset: int
    row_bytes: int


@dataclass(frozen=True)
class JangProjectionSource:
    name: str
    recipe: JangQuantizationRecipe
    tensors: tuple[_TensorRef, ...]


@dataclass(frozen=True)
class JangLayerSource:
    layer_id: int
    num_experts: int
    projections: tuple[JangProjectionSource, ...]
    storage_bytes: int


class JangExpertReader:
    """Immutable index and slice contract for one local JANG checkpoint."""

    def __init__(
        self,
        model_path: Path,
        layers: tuple[JangLayerSource, ...],
        num_experts: int,
    ) -> None:
        self.model_path = model_path
        self._layers = layers
        self.num_experts = num_experts

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    @classmethod
    def from_model_path(
        cls,
        model_path: str | os.PathLike[str],
        config: Mapping[str, Any],
    ) -> JangExpertReader:
        """Validate a local indexed checkpoint without loading expert payloads."""
        if not isinstance(config, Mapping):
            raise TypeError("JANG config must be a mapping")
        root = Path(model_path).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(f"JANG model path is not a directory: {root}")
        if config.get("model_type") != "qwen3_5_moe":
            raise ValueError("JANG expert reader requires model_type='qwen3_5_moe'")

        text_config = config.get("text_config", config)
        if not isinstance(text_config, Mapping):
            raise ValueError("JANG text_config must be a mapping")
        num_layers = _positive_int(text_config, "num_hidden_layers")
        num_experts = _positive_int(text_config, "num_experts")
        hidden_size = _positive_int(text_config, "hidden_size")
        intermediate_size = _positive_int(text_config, "moe_intermediate_size")

        quantization = config.get("quantization")
        if not isinstance(quantization, Mapping):
            raise ValueError("JANG config is missing quantization metadata")
        quantization_config = config.get("quantization_config")
        if quantization_config is not None:
            if not isinstance(quantization_config, Mapping) or \
                    quantization_config != quantization:
                raise ValueError(
                    "JANG quantization_config must exactly match quantization"
                )
        default_recipe = _recipe(quantization, context="quantization")

        index_path = root / _INDEX_NAME
        if not index_path.is_file():
            raise FileNotFoundError(f"JANG safetensors index is missing: {index_path}")
        index = _read_json(index_path)
        weight_map = index.get("weight_map") if isinstance(index, Mapping) else None
        if not isinstance(weight_map, Mapping) or not all(
            isinstance(name, str) and isinstance(shard, str)
            for name, shard in weight_map.items()
        ):
            raise ValueError("JANG safetensors index has an invalid weight_map")

        expected: dict[str, tuple[int, str, str, JangQuantizationRecipe, tuple[int, ...]]] = {}
        recipes: dict[tuple[int, str], JangQuantizationRecipe] = {}
        for layer_id in range(num_layers):
            for projection in _PROJECTION_ORDER:
                prefix = _TENSOR_PREFIX.format(layer=layer_id, projection=projection)
                override = quantization.get(prefix, {})
                if not isinstance(override, Mapping):
                    raise ValueError(f"invalid JANG quantization recipe: {prefix}")
                recipe = _recipe(
                    {
                        "mode": override.get("mode", default_recipe.mode),
                        "bits": override.get("bits", default_recipe.bits),
                        "group_size": override.get(
                            "group_size", default_recipe.group_size
                        ),
                    },
                    context=prefix,
                )
                recipes[layer_id, projection] = recipe
                output_size, input_size = (
                    (hidden_size, intermediate_size)
                    if projection == "down_proj"
                    else (intermediate_size, hidden_size)
                )
                if input_size % recipe.group_size:
                    raise ValueError(
                        f"JANG input size is not divisible by group_size: "
                        f"{prefix} input={input_size} group_size={recipe.group_size}"
                    )
                packed_columns = input_size * recipe.bits // 32
                groups = input_size // recipe.group_size
                shapes = {
                    "weight": (num_experts, output_size, packed_columns),
                    "scales": (num_experts, output_size, groups),
                    "biases": (num_experts, output_size, groups),
                }
                for field in _FIELDS:
                    name = f"{prefix}.{field}"
                    expected[name] = (
                        layer_id,
                        projection,
                        field,
                        recipe,
                        shapes[field],
                    )

        missing = sorted(set(expected) - set(weight_map))
        if missing:
            raise ValueError(f"JANG expert tensors are missing: {missing[:3]}")

        names_by_shard: dict[str, list[str]] = {}
        for name in expected:
            names_by_shard.setdefault(weight_map[name], []).append(name)

        tensor_refs: dict[str, _TensorRef] = {}
        for shard_name, names in names_by_shard.items():
            shard = _resolve_shard(root, shard_name)
            header_length, header = _read_safetensors_header(shard.path)
            with safe_open(shard.path, framework="mlx", backend="pread") as handle:
                shard_keys = set(handle.keys())
                for name in names:
                    if name not in shard_keys:
                        raise ValueError(
                            f"JANG index points to a shard without tensor {name}: "
                            f"{shard.path.name}"
                        )
                    _, _, field, _, wanted_shape = expected[name]
                    wanted_dtype = "U32" if field == "weight" else "BF16"
                    view = handle.get_slice(name)
                    shape = tuple(int(value) for value in view.get_shape())
                    dtype = str(view.get_dtype())
                    if shape != wanted_shape:
                        raise ValueError(
                            f"JANG tensor has wrong shape: {name} expected={wanted_shape} "
                            f"actual={shape}"
                        )
                    if dtype != wanted_dtype:
                        raise TypeError(
                            f"JANG tensor has wrong dtype: {name} expected={wanted_dtype} "
                            f"actual={dtype}"
                        )
                    metadata = header.get(name)
                    if not isinstance(metadata, Mapping):
                        raise ValueError(f"JANG shard header is missing tensor metadata: {name}")
                    if metadata.get("dtype") != dtype or tuple(metadata.get("shape", ())) != shape:
                        raise ValueError(f"JANG shard metadata disagrees with safe_open: {name}")
                    offsets = metadata.get("data_offsets")
                    if not (
                        isinstance(offsets, list)
                        and len(offsets) == 2
                        and all(isinstance(value, int) for value in offsets)
                    ):
                        raise ValueError(f"JANG tensor has invalid data offsets: {name}")
                    tensor_bytes = int(np.prod(shape)) * _DTYPE_BYTES[dtype]
                    if offsets[1] - offsets[0] != tensor_bytes:
                        raise ValueError(f"JANG tensor byte size disagrees with metadata: {name}")
                    tensor_refs[name] = _TensorRef(
                        shard=shard,
                        name=name,
                        shape=shape,
                        dtype=dtype,
                        data_offset=8 + header_length + offsets[0],
                        row_bytes=tensor_bytes // num_experts,
                    )
            _assert_shard_unchanged(shard)

        layers: list[JangLayerSource] = []
        for layer_id in range(num_layers):
            projections: list[JangProjectionSource] = []
            storage_bytes = 0
            for projection in _PROJECTION_ORDER:
                prefix = _TENSOR_PREFIX.format(layer=layer_id, projection=projection)
                tensors = tuple(tensor_refs[f"{prefix}.{field}"] for field in _FIELDS)
                storage_bytes += sum(tensor.row_bytes for tensor in tensors)
                projections.append(JangProjectionSource(
                    name=projection,
                    recipe=recipes[layer_id, projection],
                    tensors=tensors,
                ))
            layers.append(JangLayerSource(
                layer_id=layer_id,
                num_experts=num_experts,
                projections=tuple(projections),
                storage_bytes=storage_bytes,
            ))
        return cls(root, tuple(layers), num_experts)

    def layer_source(self, layer_id: int) -> JangLayerSource:
        if isinstance(layer_id, bool) or not isinstance(layer_id, int):
            raise TypeError("JANG layer_id must be an integer")
        if not 0 <= layer_id < self.num_layers:
            raise IndexError(f"JANG layer_id out of range: {layer_id}")
        return self._layers[layer_id]

    def expert_storage_bytes(self, layer_id: int) -> int:
        return self.layer_source(layer_id).storage_bytes

    def materialize(
        self,
        source: JangLayerSource,
        expert_id: int,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Read one expert row and return ``(up, gate, down)`` projection dicts."""
        return self.materialize_many(source, [expert_id])[0]

    def materialize_many(
        self,
        source: JangLayerSource,
        expert_ids: list[int],
    ) -> tuple[tuple[dict[str, Any], dict[str, Any], dict[str, Any]], ...]:
        """Read several expert rows with one MLX evaluation boundary."""
        if not isinstance(source, JangLayerSource):
            raise TypeError("JANG source must come from layer_source()")
        if not 0 <= source.layer_id < self.num_layers or \
                source is not self._layers[source.layer_id]:
            raise ValueError("JANG source belongs to a different reader")
        if not expert_ids:
            raise ValueError("JANG expert_ids cannot be empty")
        if len(set(expert_ids)) != len(expert_ids):
            raise ValueError("JANG expert_ids must be unique")
        for expert_id in expert_ids:
            if isinstance(expert_id, bool) or not isinstance(expert_id, int):
                raise TypeError("JANG expert_id must be an integer")
            if not 0 <= expert_id < self.num_experts:
                raise IndexError(f"JANG expert_id out of range: {expert_id}")

        shards = {
            tensor.shard
            for projection in source.projections
            for tensor in projection.tensors
        }
        for shard in shards:
            _assert_shard_unchanged(shard)

        experts: list[list[dict[str, Any]]] = []
        with ExitStack() as stack:
            descriptors = {}
            for shard in shards:
                descriptor = os.open(shard.path, os.O_RDONLY)
                stack.callback(os.close, descriptor)
                descriptors[shard] = descriptor
            finite_fields: list[tuple[_TensorRef, int, mx.array]] = []
            for expert_id in expert_ids:
                materialized: list[dict[str, Any]] = []
                for projection in source.projections:
                    fields: dict[str, Any] = {}
                    for field, tensor in zip(_FIELDS, projection.tensors, strict=True):
                        value = _read_expert_row(
                            tensor,
                            expert_id,
                            descriptors[tensor.shard],
                        )
                        if field != "weight":
                            finite_fields.append((tensor, expert_id, value))
                        fields[field] = value
                    fields.update({
                        "mode": projection.recipe.mode,
                        "bits": projection.recipe.bits,
                        "group_size": projection.recipe.group_size,
                    })
                    materialized.append(fields)
                experts.append(materialized)
            arrays = [
                value
                for expert in experts
                for projection in expert
                for field, value in projection.items()
                if field in _FIELDS
            ]
            all_finite = mx.all(mx.stack([
                mx.all(mx.isfinite(value)) for _, _, value in finite_fields
            ]))
            mx.eval(*arrays, all_finite)
            if not bool(all_finite.item()):
                invalid = next(
                    (tensor, invalid_expert_id)
                    for tensor, invalid_expert_id, value in finite_fields
                    if not bool(mx.all(mx.isfinite(value)).item())
                )
                raise ValueError(
                    f"JANG expert tensor contains non-finite values: "
                    f"{invalid[0].name} expert={invalid[1]}"
                )
        for shard in shards:
            _assert_shard_unchanged(shard)
        return tuple(tuple(expert) for expert in experts)  # type: ignore[return-value]


def _positive_int(config: Mapping[str, Any], name: str) -> int:
    value = config.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"JANG config requires a positive integer {name}")
    return value


def _recipe(candidate: Mapping[str, Any], *, context: str) -> JangQuantizationRecipe:
    mode = candidate.get("mode")
    bits = candidate.get("bits")
    group_size = candidate.get("group_size")
    if mode != "affine" or bits not in {4, 5} or group_size != 64:
        raise ValueError(
            f"unsupported JANG quantization recipe at {context}: "
            f"mode={mode!r} bits={bits!r} group_size={group_size!r}"
        )
    return JangQuantizationRecipe(mode=mode, bits=bits, group_size=group_size)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON file: {path}") from exc


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON key: {name}")
        result[name] = value
    return result


def _shard_identity(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _resolve_shard(root: Path, shard_name: str) -> _ShardRef:
    relative = Path(shard_name)
    if relative.is_absolute() or relative.suffix != ".safetensors":
        raise ValueError(f"invalid JANG shard path in index: {shard_name!r}")
    try:
        path = (root / relative).resolve(strict=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"JANG shard is missing: {shard_name}") from exc
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"JANG shard escapes the model directory: {shard_name!r}")
    return _ShardRef(path=path, identity=_shard_identity(path))


def _assert_shard_unchanged(shard: _ShardRef) -> None:
    if _shard_identity(shard.path) != shard.identity:
        raise RuntimeError(f"JANG shard changed after validation: {shard.path}")


def _read_safetensors_header(path: Path) -> tuple[int, Mapping[str, Any]]:
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"truncated safetensors file: {path}")
        header_length = int.from_bytes(prefix, "little")
        if header_length <= 0 or header_length > min(_MAX_HEADER_BYTES, size - 8):
            raise ValueError(f"invalid safetensors header length: {path}")
        payload = stream.read(header_length)
    try:
        header = json.loads(payload, object_pairs_hook=_unique_object)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid safetensors header: {path}") from exc
    if not isinstance(header, Mapping):
        raise ValueError(f"invalid safetensors header object: {path}")
    return header_length, header


def _read_expert_row(
    tensor: _TensorRef,
    expert_id: int,
    descriptor: int,
) -> mx.array:
    offset = tensor.data_offset + expert_id * tensor.row_bytes
    chunks: list[bytes] = []
    remaining = tensor.row_bytes
    while remaining:
        chunk = os.pread(descriptor, remaining, offset + tensor.row_bytes - remaining)
        if not chunk:
            raise OSError(f"short pread for JANG tensor: {tensor.name}")
        chunks.append(chunk)
        remaining -= len(chunk)
    numpy_dtype = "<u2" if tensor.dtype == "BF16" else "<u4"
    words = np.frombuffer(b"".join(chunks), dtype=numpy_dtype)
    row = mx.array(words.reshape((1, *tensor.shape[1:])))
    if tensor.dtype == "BF16":
        row = row.view(mx.bfloat16)
    wanted_shape = (1, *tensor.shape[1:])
    if tuple(row.shape) != wanted_shape:
        raise ValueError(
            f"JANG expert slice has wrong shape: {tensor.name} "
            f"expected={wanted_shape} actual={tuple(row.shape)}"
        )
    if row.dtype != _MLX_DTYPES[tensor.dtype]:
        raise TypeError(
            f"JANG expert slice has wrong dtype: {tensor.name} "
            f"expected={_MLX_DTYPES[tensor.dtype]} actual={row.dtype}"
        )
    value = row[0]
    return value


__all__ = [
    "JangExpertReader",
    "JangLayerSource",
    "JangProjectionSource",
    "JangQuantizationRecipe",
]
