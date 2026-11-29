"""DC²Net branch: models, dataset, trainer and persistence.

The heavy submodules import PyTorch, so they are resolved on first access
(PEP 562). That keeps ``plant_hsi.dl.remote`` importable on the stock installer
— which ships without torch — so a training package can still be exported.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "DC2Net",
    "DC2NetConfig",
    "DLConfig",
    "DLTrainResult",
    "MemoryBudgetError",
    "check_memory_budget",
    "count_parameters",
    "load_bundle",
    "predict_bundle",
    "save_bundle",
    "train_dc2net",
]

_LAZY: dict[str, str] = {
    "load_bundle": "plant_hsi.dl.bundle",
    "predict_bundle": "plant_hsi.dl.bundle",
    "save_bundle": "plant_hsi.dl.bundle",
    "DC2Net": "plant_hsi.dl.models.dc2net",
    "DC2NetConfig": "plant_hsi.dl.models.dc2net",
    "count_parameters": "plant_hsi.dl.models.dc2net",
    "DLConfig": "plant_hsi.dl.trainer",
    "DLTrainResult": "plant_hsi.dl.trainer",
    "MemoryBudgetError": "plant_hsi.dl.trainer",
    "check_memory_budget": "plant_hsi.dl.trainer",
    "train_dc2net": "plant_hsi.dl.trainer",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value
