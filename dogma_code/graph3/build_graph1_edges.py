from __future__ import annotations

from _graph3_adapter import load_build_edges_module

_SOURCE_MODULE = load_build_edges_module()

for _name in dir(_SOURCE_MODULE):
    if _name.startswith("__"):
        continue
    globals()[_name] = getattr(_SOURCE_MODULE, _name)

__all__ = [name for name in dir(_SOURCE_MODULE) if not name.startswith("_")]
