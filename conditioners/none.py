from __future__ import annotations

from utils.registry import CONDITIONER_REGISTRY


@CONDITIONER_REGISTRY.register("none")
class NoneConditioner:
    def __init__(self, cfg=None):
        self.cfg = cfg

    def __call__(self, batch, path_out):
        return batch, path_out

