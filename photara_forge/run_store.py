"""Per-run artifact storage and version history."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

from photara_forge.evaluator.report import EvaluationReport
from photara_forge.evaluator.visualize import write_rgb
from photara_forge.renderer.software import RenderResult
from photara_forge.scene.geometry import build_scene_meshes
from photara_forge.scene.graph import SceneGraph


class RunStore:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.versions_dir = self.run_dir / "versions"
        self.candidates_dir = self.run_dir / "candidates"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.candidates_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "history.json").touch(exist_ok=True)
        if not (self.run_dir / "history.json").read_text(encoding="utf-8").strip():
            self.write_json(self.run_dir / "history.json", [])

    def next_version_number(self) -> int:
        numbers = []
        for path in self.versions_dir.glob("v[0-9][0-9][0-9][0-9]"):
            try:
                numbers.append(int(path.name[1:]))
            except ValueError:
                continue
        return (max(numbers) + 1) if numbers else 0

    def version_exists(self, version: int) -> bool:
        return (self.versions_dir / f"v{version:04d}").exists()

    def snapshot(
        self,
        scene: SceneGraph,
        report: EvaluationReport,
        score: float,
        *,
        renders: Mapping[str, RenderResult] | None = None,
        overlays: Mapping[str, Mapping[str, np.ndarray]] | None = None,
        tag: str = "",
        accepted: bool = True,
    ) -> Path:
        version_dir = self.versions_dir / scene.version_label
        if version_dir.exists():
            raise FileExistsError(f"version already exists: {version_dir}")
        version_dir.mkdir(parents=True)
        scene.save(version_dir / "scene.json")
        report.save(version_dir / "report.json")
        mesh_dir = version_dir / "meshes"
        mesh_dir.mkdir()
        for part_id, mesh in build_scene_meshes(scene).items():
            mesh.export(mesh_dir / f"{part_id}.obj")
            mesh.export(mesh_dir / f"{part_id}.ply")
        if renders:
            for view_name, render in renders.items():
                render_dir = version_dir / "renders" / view_name
                render_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(
                    str(render_dir / "mask.png"),
                    render.mask.astype(np.uint8) * 255,
                )
                np.save(render_dir / "depth.npy", render.depth.astype(np.float32))
                np.save(render_dir / "normal.npy", render.normal.astype(np.float32))
                np.save(render_dir / "part_ids.npy", render.part_ids)
        if overlays:
            for view_name, images in overlays.items():
                overlay_dir = version_dir / "diagnostics" / view_name
                for kind, image in images.items():
                    write_rgb(overlay_dir / f"{kind}.png", image)
        record = {
            "version": scene.version,
            "version_label": scene.version_label,
            "parent_version": scene.parent_version,
            "score": float(score),
            "metrics": report.metrics,
            "tag": tag,
            "accepted": bool(accepted),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.write_json(version_dir / "version.json", record)
        index = self.read_json(self.run_dir / "index.json", [])
        index.append(record)
        self.write_json(self.run_dir / "index.json", index)
        if accepted:
            self.write_json(self.run_dir / "best.json", record)
        return version_dir

    def record_candidate(
        self,
        record: dict[str, Any],
        scene: SceneGraph | None = None,
        report: EvaluationReport | None = None,
    ) -> Path:
        candidate_dir = self.candidates_dir / str(record["candidate_id"])
        candidate_dir.mkdir(parents=True, exist_ok=True)
        self.write_json(candidate_dir / "candidate.json", record)
        if scene is not None:
            scene.save(candidate_dir / "scene.json")
        if report is not None:
            report.save(candidate_dir / "report.json")
        history = self.read_json(self.run_dir / "history.json", [])
        history.append(record)
        self.write_json(self.run_dir / "history.json", history)
        return candidate_dir

    def load_scene(self, version_label: str) -> SceneGraph:
        path = self.versions_dir / version_label / "scene.json"
        if not path.exists():
            raise FileNotFoundError(path)
        return SceneGraph.load(path)

    def best_record(self) -> dict[str, Any] | None:
        path = self.run_dir / "best.json"
        if not path.exists():
            return None
        return self.read_json(path, None)

    def write_json(self, path: str | Path, value: Any) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_json_safe(value), indent=2), encoding="utf-8")
        return path

    @staticmethod
    def read_json(path: str | Path, default: Any = None) -> Any:
        path = Path(path)
        if not path.exists():
            return default
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return default
        return json.loads(text)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    return value
