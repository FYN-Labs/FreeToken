"""Torch free MLX implementation of FreeToken's expert bank slot cache."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Callable

from freetoken.expert_banks import ExpertBanks


class MLXOffloadMoeCache:
    """Unified cross layer LRU cache for evaluated MLX expert weights."""

    def __init__(self, banks: ExpertBanks, num_experts: int, cache_size: int,
                 materialize: Callable[[Any, int], Any], *,
                 materialize_many: Callable[[Any, list[int]], Any] | None = None,
                 eviction_policy: str = "lru",
                 log: Callable[[str], None] | None = None) -> None:
        if cache_size < 1:
            raise ValueError("MLX expert cache size must be at least 1")
        sources = banks.sources.get("experts", ())
        if not sources or num_experts < 1:
            raise ValueError("MLX expert banks must contain layers and experts")
        if eviction_policy not in {"lru", "slru"}:
            raise ValueError("MLX expert cache policy must be lru or slru")
        self.banks = banks
        self.num_layers = len(sources)
        self.num_experts = num_experts
        self.cache_size = cache_size
        self._materialize = materialize
        self._materialize_many = materialize_many
        self._log = log
        self.eviction_policy = eviction_policy
        self._slots: OrderedDict[tuple[int, int], Any] = OrderedDict()
        self._probation: OrderedDict[tuple[int, int], None] = OrderedDict()
        self._protected: OrderedDict[tuple[int, int], None] = OrderedDict()
        self._requests = 0
        self._protected_capacity = self._slru_protected_capacity()
        self.hits = self.misses = self.loads = self.evictions = 0

    def ensure_expert(self, layer_id: int, expert_id: int) -> Any:
        return self.ensure_experts(layer_id, [expert_id])[0]

    def ensure_experts(self, layer_id: int, expert_ids: list[int]) -> list[Any]:
        if not 0 <= layer_id < self.num_layers:
            raise IndexError(f"layer id {layer_id} outside expert bank")
        if not expert_ids:
            return []
        if len(set(expert_ids)) != len(expert_ids):
            raise ValueError("batched MLX expert ids must be unique")
        for expert_id in expert_ids:
            if not 0 <= expert_id < self.num_experts:
                raise IndexError(f"expert id {expert_id} outside expert bank")
        self._requests += len(expert_ids)
        if self.eviction_policy == "slru":
            self._protected_capacity = self._slru_protected_capacity()

        source = self.banks.sources["experts"][layer_id]
        missing = [
            expert_id for expert_id in expert_ids
            if (layer_id, expert_id) not in self._slots
        ]
        if missing:
            if self._materialize_many is None:
                loaded = [self._materialize(source, expert_id) for expert_id in missing]
            else:
                loaded = list(self._materialize_many(source, missing))
            if len(loaded) != len(missing):
                raise RuntimeError("batched MLX expert materializer returned wrong count")
            loaded_by_id = dict(zip(missing, loaded, strict=True))
        else:
            loaded_by_id = {}

        # Resolve every hit before admitting misses. A miss admitted earlier in
        # the request may evict an expert that appears later in expert_ids;
        # snapshotting hits first keeps the batch atomic from the caller's view.
        resolved_by_id = {}
        for expert_id in expert_ids:
            key = (layer_id, expert_id)
            if key in self._slots:
                self.hits += 1
                value = self._slots[key]
                if self.eviction_policy == "lru":
                    self._slots.move_to_end(key)
                elif key in self._protected:
                    self._protected.move_to_end(key)
                else:
                    self._probation.pop(key)
                    self._protected[key] = None
                    if len(self._protected) > self._protected_capacity:
                        demoted, _ = self._protected.popitem(last=False)
                        self._probation[demoted] = None
                self._emit("hit", key)
                resolved_by_id[expert_id] = value

        for expert_id in missing:
            key = (layer_id, expert_id)
            value = loaded_by_id[expert_id]
            self.misses += 1
            self.loads += 1
            if len(self._slots) == self.cache_size:
                evicted = self._evict_one()
                self.evictions += 1
                self._emit("evict", evicted)
            self._slots[key] = value
            if self.eviction_policy == "slru":
                self._probation[key] = None
            self._emit("miss", key)
            resolved_by_id[expert_id] = value
        return [resolved_by_id[expert_id] for expert_id in expert_ids]

    def _evict_one(self) -> tuple[int, int]:
        if self.eviction_policy == "lru":
            key, _ = self._slots.popitem(last=False)
            return key
        segment = self._probation if self._probation else self._protected
        key, _ = segment.popitem(last=False)
        self._slots.pop(key)
        return key

    def _slru_protected_capacity(self) -> int:
        fraction = 0.80 if self._requests > 4 * self.cache_size else 0.10
        return max(1, int(self.cache_size * fraction))

    def _emit(self, event: str, key: tuple[int, int]) -> None:
        if self._log is not None:
            self._log(f"expert_cache event={event} layer={key[0]} expert={key[1]}")

    def resize(self, cache_size: int) -> None:
        if cache_size < 1:
            raise ValueError("MLX expert cache size must be at least 1")
        self.cache_size = cache_size
        self._protected_capacity = self._slru_protected_capacity()
        while len(self._protected) > self._protected_capacity:
            demoted, _ = self._protected.popitem(last=False)
            self._probation[demoted] = None
        while len(self._slots) > cache_size:
            evicted = self._evict_one()
            self.evictions += 1
            self._emit("evict", evicted)

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "loads": self.loads,
                "evictions": self.evictions, "resident": len(self._slots),
                "capacity": self.cache_size}


__all__ = ["MLXOffloadMoeCache"]
