"""Peak memory of this process as the operating system accounts it.

On macOS the number that matters for a RAM budget is the physical footprint: it includes the Metal
buffers MLX allocates and the buffers MLX keeps in its cache, neither of which shows up in the
resident set size. ``mx.get_peak_memory`` counts only arrays in use, so it is a lower bound.
"""

from __future__ import annotations

import ctypes
import os
import resource
import sys

_RUSAGE_INFO_V4 = 4
# struct rusage_info_v4: a 16-byte uuid, then 64-bit fields. ri_resident_size is field 6,
# ri_phys_footprint field 7 and ri_lifetime_max_phys_footprint field 28.
_UUID_WORDS, _FOOTPRINT, _LIFETIME_MAX = 2, 7, 28


def _rusage_v4() -> list[int] | None:
    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        buf = (ctypes.c_uint64 * 64)()  # larger than the struct (37 words)
        if lib.proc_pid_rusage(os.getpid(), _RUSAGE_INFO_V4, ctypes.byref(buf)) != 0:
            return None
    except (OSError, AttributeError):
        return None
    return list(buf)


def peak_footprint_bytes() -> int | None:
    """Largest physical footprint this process has had (what ``/usr/bin/time -l`` prints as peak memory
    footprint), or None where the call is unavailable."""
    words = _rusage_v4()
    return int(words[_UUID_WORDS + _LIFETIME_MAX]) if words else None


def footprint_bytes() -> int | None:
    """Current physical footprint, or None where the call is unavailable."""
    words = _rusage_v4()
    return int(words[_UUID_WORDS + _FOOTPRINT]) if words else None


def max_rss_bytes() -> int:
    """Largest resident set size so far (``ru_maxrss`` is bytes on macOS and kilobytes on Linux)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss) if sys.platform == "darwin" else int(rss) * 1024


def limit_mlx_cache(limit_bytes: int = 0) -> int:
    """Cap the buffer cache MLX keeps for reuse and return the previous cap.

    Freed MLX buffers stay in that cache and count toward the footprint. With the default cap one
    backward pass at the training context cap measured about 1 GB more footprint than with a cap of 0,
    at no measurable cost in speed, so training runs with 0.
    """
    import mlx.core as mx

    previous = mx.set_cache_limit(int(limit_bytes))
    mx.clear_cache()
    return int(previous)
