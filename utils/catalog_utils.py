"""
Shared helpers for catalog-style lazy imports.

Catalog modules map config keys to implementation module paths. Importing a module
triggers `@REGISTRY.register(...)` side effects. This helper keeps all catalogs
consistent and avoids copy/paste bugs.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Mapping


def ensure_loaded(
    *,
    name: str,
    kind: str,
    modules: Mapping[str, str],
    registry: Any,
    dependency_hint: Callable[[str, str | None], str | None] | None = None,
) -> str:
    if name not in modules:
        valid = ", ".join(sorted(modules))
        raise ValueError(f"Unknown {kind}: {name!r}. Valid keys: {valid}")

    module_path = modules[name]
    try:
        importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        missing = getattr(exc, "name", None)
        if dependency_hint is not None:
            hint = dependency_hint(name, missing)
            if hint:
                raise ImportError(hint) from exc
        raise

    if name not in registry:
        registered = ", ".join(sorted(registry.keys())) or "(none)"
        raise RuntimeError(
            f"{kind.capitalize()} {name!r} was loaded from {module_path!r} but is not registered. "
            f"Check that @{kind.upper()}_REGISTRY.register(...) uses the same key as in "
            f"{kind.upper()}_MODULES. Currently registered: {registered}"
        )

    return module_path

