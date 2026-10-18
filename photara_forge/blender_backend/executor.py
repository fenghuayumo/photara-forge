"""Locate and run Blender in background mode."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


class BlenderNotFoundError(RuntimeError):
    pass


def find_blender_executable(explicit: str | None = None) -> str | None:
    if explicit:
        path = Path(explicit)
        if path.exists():
            return str(path)
        found = shutil.which(explicit)
        if found:
            return found
        return None
    env_path = os.environ.get("BLENDER_BIN") or os.environ.get("BLENDER_EXECUTABLE")
    if env_path and Path(env_path).exists():
        return env_path
    for name in ("blender", "blender.exe"):
        found = shutil.which(name)
        if found:
            return found
    candidates: list[Path] = []
    if os.name == "nt":
        base = Path("C:/Program Files/Blender Foundation")
        if base.exists():
            candidates.extend(sorted(base.glob("Blender */blender.exe"), reverse=True))
    elif os.sys.platform == "darwin":
        candidates.append(Path("/Applications/Blender.app/Contents/MacOS/Blender"))
    else:
        candidates.extend(
            [
                Path("/usr/bin/blender"),
                Path("/usr/local/bin/blender"),
                Path("/opt/blender/blender"),
            ]
        )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def run_blender_script(
    script_path: str | Path,
    *,
    blender_bin: str | None = None,
    timeout: float = 600.0,
    log_path: str | Path | None = None,
) -> dict:
    executable = find_blender_executable(blender_bin)
    if not executable:
        raise BlenderNotFoundError(
            "Blender was not found. Set BLENDER_BIN or pass --blender <path>."
        )
    script_path = Path(script_path).resolve()
    command = [
        executable,
        "--background",
        "--factory-startup",
        "--python",
        str(script_path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(script_path.parent),
    )
    log = completed.stdout + ("\n" + completed.stderr if completed.stderr else "")
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(log, encoding="utf-8")
    succeeded = (
        completed.returncode == 0
        and "PHOTARA_FORGE_BLENDER_DONE" in completed.stdout
    )
    return {
        "status": "completed" if succeeded else "failed",
        "returncode": completed.returncode,
        "blender": executable,
        "command": command,
        "log": log,
        "log_path": str(log_path) if log_path else None,
    }
