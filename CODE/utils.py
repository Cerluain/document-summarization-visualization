"""Small helpers: timing + memory logging, JSON I/O."""
import json
import os
import resource
import sys
import time
from contextlib import contextmanager

import psutil


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports kilobytes
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


@contextmanager
def track(log: dict, key: str):
    """Record wall-clock seconds and memory (RSS delta + process peak) into log[key]."""
    proc = psutil.Process(os.getpid())
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    yield
    log[key] = {
        "seconds": round(time.perf_counter() - t0, 3),
        "rss_delta_mb": round((proc.memory_info().rss - rss0) / 2**20, 1),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
    }
    print(f"  [{key}] {log[key]['seconds']:.1f}s, peak RSS {log[key]['peak_rss_mb']:.0f} MB")


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path, default=None):
    if not path.exists():
        return {} if default is None else default
    with open(path) as f:
        return json.load(f)
