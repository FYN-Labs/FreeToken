"""Backend neutral expert bank contract shared by CUDA and MLX runtimes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExpertBanks:
    """Checkpoint backed expert sources normalized for a runtime cache."""

    quant_format: str
    sources: dict[str, Any]
    gate_up_alpha: Any | None = field(default=None)
    down_alpha: Any | None = field(default=None)
    layer_residency: list[str] | None = field(default=None)
    streamed: bool = False


__all__ = ["ExpertBanks"]
