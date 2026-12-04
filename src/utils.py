"""Shared helpers: logging, seeding, hashing, JSON I/O and stage caching."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str = "cmp6202", log_file: Path | None = None) -> logging.Logger:
    """Return a configured logger (console + optional file). Idempotent."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(logging.Formatter(_LOG_FORMAT, "%H:%M:%S"))
        logger.addHandler(console)
        logger.propagate = False
    if log_file is not None and not any(
        isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file.resolve()
        for h in logger.handlers
    ):
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(fh)
    return logger


def set_global_seed(seed: int) -> None:
    """Seed Python and NumPy RNGs. Estimators also receive ``random_state``."""
    random.seed(seed)
    np.random.seed(seed)


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, used to prove the raw data and frozen config are unchanged."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(obj: Any) -> Any:
    """Make NumPy / Path objects JSON-serialisable."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serialisable: {type(obj)}")


def save_json(obj: Any, path: Path) -> None:
    """Write JSON with stable key order so diffs and hashes are deterministic."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=_json_default)
        fh.write("\n")


def load_json(path: Path) -> Any:
    """Read a JSON file."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def config_fingerprint(cfg: Any) -> str:
    """Short hash of the raw-data file and every non-path setting of ``cfg``.

    A cached stage is only reused when this fingerprint is unchanged, so editing a
    setting (for example the CV design or a search budget) or the raw data triggers
    a recompute instead of silently serving stale results. Code changes are not
    covered: after editing ``src/`` run with ``--recompute``.
    """
    from dataclasses import asdict, is_dataclass

    settings = {
        k: v for k, v in (asdict(cfg) if is_dataclass(cfg) else dict(cfg)).items() if not isinstance(v, Path)
    }
    raw = getattr(cfg, "raw_csv", None)
    data_hash = file_sha256(raw) if raw is not None and Path(raw).exists() else "no-raw-file"
    blob = json.dumps({"data": data_hash, "settings": settings}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def cached_stage(
    cache_dir: Path,
    name: str,
    func: Callable[[], Any],
    recompute: bool = False,
    fingerprint: str | None = None,
) -> Any:
    """Run ``func`` once and cache its result; reuse the cache on later runs.

    Caching makes ``run_all.py`` restartable: an interrupted run resumes from the
    last completed stage instead of repeating hours of cross-validation. When a
    ``fingerprint`` is given it is stored next to the cache file; a cache whose stored
    fingerprint differs (changed data or settings) is recomputed. A cache with no stored
    fingerprint (written before this check existed) is accepted and stamped.
    """
    path = cache_dir / f"{name}.joblib"
    stamp = cache_dir / f"{name}.fingerprint"
    if path.exists() and not recompute:
        if fingerprint is None:
            return joblib.load(path)
        if not stamp.exists():
            stamp.write_text(fingerprint, encoding="utf-8")
            return joblib.load(path)
        if stamp.read_text(encoding="utf-8").strip() == fingerprint:
            return joblib.load(path)
    result = func()
    cache_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, path, compress=3)
    if fingerprint is not None:
        stamp.write_text(fingerprint, encoding="utf-8")
    return result


@contextmanager
def timer(logger: logging.Logger, label: str):
    """Log the wall-clock duration of a block (used to evidence efficiency)."""
    start = time.perf_counter()
    yield
    logger.info("%s finished in %.1f s", label, time.perf_counter() - start)


def signed(x: float, d: int = 3) -> str:
    """Signed difference to d decimals, with plain zero instead of "-0.000" or "+0.000"."""
    out = f"{x:+.{d}f}"
    return f"{0:.{d}f}" if float(out) == 0 else out
