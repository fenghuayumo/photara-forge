"""Small, dependency-light serialization and provenance helpers."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(value, base):
    value = os.path.expandvars(str(value))
    if re.search(r"\$\{[^}]+\}|%[A-Za-z_][A-Za-z_0-9]*%", value):
        raise ValueError(f"Unresolved environment variable in path: {value}")
    path = Path(value).expanduser()
    return str((Path(base) / path).resolve() if not path.is_absolute() else path.resolve())


def matrix(value, name="transform", *, rigid=True):
    result = np.asarray(value, dtype=float)
    if result.shape != (4, 4) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    if not np.allclose(result[3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError(f"{name} has an invalid homogeneous last row")
    if rigid and (not np.allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-5)
                  or not np.isclose(np.linalg.det(result[:3, :3]), 1, atol=1e-5)):
        raise ValueError(f"{name} must be rigid, with no scale/reflection")
    return result


def artifact_hashes(directory):
    return {str(p.relative_to(directory)): sha256(p)
            for p in sorted(Path(directory).rglob("*")) if p.is_file() and p.name != "stage.json"}
