from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mlx.core", reason="MLX tests require the freetoken[mlx] extra")

import mlx.core as mx

from freetoken.mlx_models.qwen3_5_moe import JangExpertReader


ROOT_ENV = "FREETOKEN_ORNITH_JANG_ROOT"
CONFIG_SHA256 = "c23b9da3f86048d72a059bcfdeed997239a1df75faf6f89cb653671dd5404daf"
LAYER0_HASHES = {
    ("down_proj", "biases"): "ee51a14eb4875370b88cd4de85a3b0c71e109f4004f1b79b3c34f390a34ee538",
    ("down_proj", "scales"): "a1eb3e823598df53db23c90695b2054449c1f42d4f8000e8ee54047d89913553",
    ("down_proj", "weight"): "38958cb6c2493a39ae05223b98366744bc7b2887358346e14c67b6ae3528f5bd",
    ("gate_proj", "biases"): "691cc0f61fea845d19199703990fc4c275c261576b4fd31a0fd13c209853c725",
    ("gate_proj", "scales"): "36ce08e880963cdddf311316dfe2c9121fa898e8455a1c5d0907de79e1a6e2e3",
    ("gate_proj", "weight"): "ec36355ecc2f3262af4f9de7934fefb1e38b13d6f8138f904ad60f4170ba35f8",
    ("up_proj", "biases"): "945a47ce59b8715526cd6a96a7df0a5895fec9483f41bd8da04c4eca604d01c5",
    ("up_proj", "scales"): "d15693583cbfb96cb4249163a98bfa51a16c6cb521ddbbb6d656336a8079e6ca",
    ("up_proj", "weight"): "e8236db88274e7adea29dc28e9646282a8e0a1b69f51eae615cff9eff069cb2c",
}


def _raw_bytes(value: mx.array) -> bytes:
    if value.dtype == mx.bfloat16:
        value = value.view(mx.uint16)
    return np.asarray(value).tobytes(order="C")


@pytest.mark.slow
@pytest.mark.needs_weights
def test_pinned_ornith_jang_contract_and_known_rows():
    root_value = os.environ.get(ROOT_ENV)
    if not root_value:
        pytest.skip(f"set {ROOT_ENV} to the already local pinned checkpoint")
    root = Path(root_value).expanduser().resolve(strict=True)
    config_path = root / "config.json"
    config_bytes = config_path.read_bytes()
    assert hashlib.sha256(config_bytes).hexdigest() == CONFIG_SHA256
    config = json.loads(config_bytes)

    reader = JangExpertReader.from_model_path(root, config)
    assert (reader.num_layers, reader.num_experts) == (40, 256)
    bit_counts = {4: 0, 5: 0}
    for layer_id in range(reader.num_layers):
        for projection in reader.layer_source(layer_id).projections:
            bit_counts[projection.recipe.bits] += 1
    assert bit_counts == {4: 97, 5: 23}
    assert reader.expert_storage_bytes(0) == 1_769_472
    assert reader.expert_storage_bytes(28) == 1_900_544
    assert reader.expert_storage_bytes(29) == 2_031_616

    up, gate, down = reader.materialize(reader.layer_source(0), 0)
    projections = {"up_proj": up, "gate_proj": gate, "down_proj": down}
    assert sum(
        value.nbytes
        for projection in projections.values()
        for field, value in projection.items()
        if field in {"weight", "scales", "biases"}
    ) == 1_769_472
    for projection_name, projection in projections.items():
        for field in ("weight", "scales", "biases"):
            assert hashlib.sha256(_raw_bytes(projection[field])).hexdigest() == (
                LAYER0_HASHES[projection_name, field]
            )

    layer28 = reader.layer_source(28)
    layer29 = reader.layer_source(29)
    assert [projection.recipe.bits for projection in layer28.projections] == [5, 4, 4]
    assert [projection.recipe.bits for projection in layer29.projections] == [5, 5, 4]
    assert all(
        bool(mx.all(mx.isfinite(value)).item())
        for expert in (
            reader.materialize(layer28, 0),
            reader.materialize(layer29, 255),
        )
        for projection in expert
        for field, value in projection.items()
        if field in {"scales", "biases"}
    )

    layer31_shards = {
        projection.name: {
            tensor.shard.path.name for tensor in projection.tensors
        }
        for projection in reader.layer_source(31).projections
    }
    assert layer31_shards["gate_proj"] != layer31_shards["up_proj"]
    assert layer31_shards["up_proj"] == layer31_shards["down_proj"]
