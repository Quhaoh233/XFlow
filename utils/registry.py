"""
Lightweight string registry utilities.

This module holds:
- `Registry`: a tiny key -> object mapping with a `@register()` decorator.
- Global registries for each pluggable subsystem (dataset/model/solver/...).

Keeping registries in a lightweight module avoids circular imports and keeps
component modules independent from any builder/runtime code.
"""

from __future__ import annotations

from typing import Any, Callable, TypeVar

F = TypeVar("F")


class Registry:
    """
    Map a readable string key to a class or factory function.

    Example:
        @MODEL_REGISTRY.register("mlp")
        class FlowMLP: ...
    """

    def __init__(self, name: str):
        self.name = name
        self._items: dict[str, Any] = {}

    def register(self, key: str) -> Callable[[F], F]:
        def decorator(obj: F) -> F:
            if key in self._items:
                raise ValueError(f"{key} is already registered in {self.name}")
            self._items[key] = obj
            return obj

        return decorator

    def get(self, key: str) -> Any:
        if key not in self._items:
            raise KeyError(f"{key} is not registered in {self.name}")
        return self._items[key]

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def keys(self) -> list[str]:
        return list(self._items.keys())


# Global registries (pluggable subsystems)
DATASET_REGISTRY = Registry("dataset")
DATALOADER_REGISTRY = Registry("dataloader")
COUPLING_REGISTRY = Registry("coupling")
PATH_REGISTRY = Registry("path")
MODEL_REGISTRY = Registry("model")
LOSS_REGISTRY = Registry("loss")
SOLVER_REGISTRY = Registry("solver")
METRIC_REGISTRY = Registry("metric")
CONDITIONER_REGISTRY = Registry("conditioner")
EVAL_ADAPTER_REGISTRY = Registry("eval_adapter")
SAMPLER_REGISTRY = Registry("sampler")

