"""Persistent storage for enrolled face templates."""

from __future__ import annotations

from pathlib import Path

from face_validation.config import PROJECT_ROOT
from face_validation.store.base import TemplateStore
from face_validation.store.sqlite_store import SqliteTemplateStore

__all__ = ["TemplateStore", "SqliteTemplateStore", "open_store"]


def open_store(cfg) -> TemplateStore:
    """Build the configured store from an AppConfig (or a bare StoreConfig).

    The `memory` backend maps to an in-process SQLite database, so tests and
    production share one code path — only the file location differs.
    """
    store_cfg = getattr(cfg, "store", cfg)
    if store_cfg.backend == "memory":
        return SqliteTemplateStore(":memory:")

    path = Path(store_cfg.path)
    if not path.is_absolute():
        resolver = getattr(cfg, "resolve_path", None)
        path = resolver(store_cfg.path) if resolver else PROJECT_ROOT / path
    return SqliteTemplateStore(path)
