"""Small bounded, stat-validated file-read cache."""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import Final

from .config import MAX_CACHE_ENTRIES

_cache: Final[OrderedDict[tuple, str]] = OrderedDict()


def read_text_cached(path: str) -> str:
    """Read a file, cached against (path, mtime, size) so stale data is never served."""
    stat = os.stat(path)
    key = (path, stat.st_mtime_ns, stat.st_size)
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]

    with open(path, encoding="utf-8") as f:
        content = f.read()

    _cache[key] = content
    if len(_cache) > MAX_CACHE_ENTRIES:
        _cache.popitem(last=False)
    return content


def invalidate_cache(path: str) -> None:
    """Drop cached entries for a given path (called after writes/edits)."""
    for key in [k for k in _cache if k[0] == path]:
        del _cache[key]


def clear_cache() -> None:
    """Clear the entire cache (mainly useful for tests)."""
    _cache.clear()


def cache_size() -> int:
    """Return the number of cached entries (mainly useful for tests)."""
    return len(_cache)