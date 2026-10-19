"""Editable ring cages. Polygon faces remain quads; triangulation is evaluation-only."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import trimesh


@dataclass
class Ring:
    center: list[float]
    radii: list[float]


@dataclass
class LoopPart:
    id: str
    rings: list[Ring]
    sides: int = 16
    # Columns: two section directions and the longitudinal direction.
    frame: list[list[float]] = field(default_factory=lambda: np.eye(3).tolist())
    # Explicit optimization permissions; e.g. "0.radius_x": [0.1, 0.3].
    bounds: dict[str, list[float]] = field(default_factory=dict)
    parameter_groups: dict[str, list[str]] = field(default_factory=dict)

    def value(self, key: str) -> float:
        index, name = key.split(".")
        if not index.isdecimal() or int(index) >= len(self.rings):
            raise ValueError("invalid ring index")
        ring = self.rings[int(index)]
        if name in ("radius_x", "radius_y"):
            return float(ring.radii[("radius_x", "radius_y").index(name)])
        return float(ring.center[("center_x", "center_y", "center_z").index(name)])

    def set_value(self, key: str, value: float) -> None:
        if key not in self.bounds or not np.isfinite(value):
            raise ValueError(f"parameter is protected or invalid: {self.id}.{key}")
        low, high = self.bounds[key]
        if not low <= value <= high:
            raise ValueError(f"parameter outside bounds: {self.id}.{key}")
        index, name = key.split(".")
        self.value(key)  # Validate index and field before mutation.
        ring = self.rings[int(index)]
        if name in ("radius_x", "radius_y"):
            ring.radii[("radius_x", "radius_y").index(name)] = float(value)
        else:
            ring.center[("center_x", "center_y", "center_z").index(name)] = float(value)

    def validate(self) -> None:
        if not self.id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in self.id):
            raise ValueError("part IDs must be safe alphanumeric names")
        if isinstance(self.sides, bool) or not isinstance(self.sides, int) or self.sides < 8 or self.sides % 4:
            raise ValueError("sides must be a multiple of four, >=8")
        frame = np.asarray(self.frame, float)
        if frame.shape != (3, 3) or not np.isfinite(frame).all() or not np.allclose(frame.T @ frame, np.eye(3), atol=1e-7) or not np.isclose(np.linalg.det(frame), 1):
            raise ValueError("frame must be a right-handed orthonormal matrix")
        if len(self.rings) < 2:
            raise ValueError("at least two rings are required")
        for ring in self.rings:
            if np.shape(ring.center) != (3,) or np.shape(ring.radii) != (2,) or not np.isfinite([*ring.center, *ring.radii]).all() or min(ring.radii) <= 0:
                raise ValueError("rings require finite centers and positive radii")
        axial = np.asarray([r.center for r in self.rings]) @ frame[:, 2]
        if np.any(np.diff(axial) <= 1e-8):
            raise ValueError("ring centers must increase along the frame axis")
        for key, limits in self.bounds.items():
            if len(limits) != 2 or not np.isfinite(limits).all() or limits[0] > limits[1] or not limits[0] <= self.value(key) <= limits[1]:
                raise ValueError(f"invalid parameter bounds/value: {self.id}.{key}")
        for name, keys in self.parameter_groups.items():
            if not name or not keys or len(set(keys)) != len(keys) or any(k not in self.bounds for k in keys):
                raise ValueError("groups must contain unique, explicitly editable parameter keys")
            if len({k.split('.')[1] for k in keys}) != 1:
                raise ValueError("group parameters must share the same field")

    def cage(self) -> "QuadCage":
        self.validate()
        m = self.sides // 4
        # Square-grid caps share their perimeter vertices with the section rings.
        perimeter = ([(i, 0) for i in range(m)] + [(m, j) for j in range(m)]
                     + [(i, m) for i in range(m, 0, -1)] + [(0, j) for j in range(m, 0, -1)])
        angles = np.array([np.arctan2(2*j/m-1, 2*i/m-1) for i, j in perimeter])
        frame = np.asarray(self.frame)
        vertices, faces = [], []
        for ring in self.rings:
            section = np.column_stack((np.cos(angles)*ring.radii[0], np.sin(angles)*ring.radii[1], np.zeros(self.sides)))
            vertices.extend((section @ frame.T + ring.center).tolist())
        for k in range(len(self.rings)-1):
            for j in range(self.sides):
                a, b = k*self.sides+j, k*self.sides+(j+1)%self.sides
                faces.append([a, b, b+self.sides, a+self.sides])
        for end in (0, len(self.rings)-1):
            ring = self.rings[end]
            ids = {p: end*self.sides+j for j, p in enumerate(perimeter)}
            for i in range(1, m):
                for j in range(1, m):
                    x, y = 2*i/m-1, 2*j/m-1
                    radius = max(abs(x), abs(y))
                    angle = np.arctan2(y, x)
                    point = np.array([radius*np.cos(angle)*ring.radii[0], radius*np.sin(angle)*ring.radii[1], 0.0])
                    ids[i, j] = len(vertices)
                    vertices.append((frame @ point + ring.center).tolist())
            for i in range(m):
                for j in range(m):
                    f = [ids[i,j], ids[i+1,j], ids[i+1,j+1], ids[i,j+1]]
                    faces.append(f[::-1] if end == 0 else f)
        return QuadCage(np.asarray(vertices, float), np.asarray(faces, int))


@dataclass
class QuadCage:
    vertices: np.ndarray
    quads: np.ndarray

    def triangles(self) -> trimesh.Trimesh:
        faces = np.concatenate((self.quads[:, [0,1,2]], self.quads[:, [0,2,3]]))
        return trimesh.Trimesh(vertices=self.vertices.copy(), faces=faces, process=False)

    def quality(self) -> dict:
        p = self.vertices[self.quads]
        edges = np.roll(p, -1, axis=1)-p
        lengths = np.linalg.norm(edges, axis=2)
        previous = np.roll(p, 1, axis=1)-p
        cosine = np.sum(edges*previous, axis=2)/np.maximum(lengths*np.linalg.norm(previous, axis=2), 1e-30)
        angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        indexed = np.stack((self.quads, np.roll(self.quads, -1, axis=1)), axis=2).reshape(-1,2)
        _, counts = np.unique(np.sort(indexed, axis=1), axis=0, return_counts=True)
        valence = np.bincount(np.unique(np.sort(indexed, axis=1), axis=0).ravel(), minlength=len(self.vertices))
        mesh = self.triangles()
        normals = np.cross(edges[:,0], -edges[:,3])
        other = np.cross(edges[:,1], edges[:,2])
        dots = np.sum(normals*other, axis=1)/np.maximum(np.linalg.norm(normals,axis=1)*np.linalg.norm(other,axis=1),1e-30)
        return dict(vertices=len(self.vertices), faces=len(self.quads), quad_fraction=1.0,
                    boundary_edges=int(np.sum(counts==1)), non_manifold_edges=int(np.sum(counts>2)),
                    degenerate_triangles=int(np.sum(mesh.area_faces < 1e-12)),
                    winding_consistent=bool(mesh.is_winding_consistent),
                    connected_components=len(mesh.split(only_watertight=False)),
                    min_angle_degrees=float(angles.min()),
                    max_edge_ratio=float(np.max(lengths.max(axis=1)/np.maximum(lengths.min(axis=1),1e-30))),
                    max_warp_degrees=float(np.degrees(np.arccos(np.clip(dots,-1,1))).max()),
                    low_angle_faces=int(np.sum(angles.min(axis=1)<15)),
                    folded_faces=int(np.sum(dots<0)),
                    quality_penalty=float(np.maximum(15-angles,0).sum()/15 + np.maximum(-dots,0).sum()),
                    irregular_vertices=int(np.sum(valence != 4)),
                    self_intersection_checked=False)


@dataclass
class LoopModel:
    parts: list[LoopPart]
    units: str = "arbitrary"

    def validate(self) -> None:
        if not self.parts or len({p.id for p in self.parts}) != len(self.parts):
            raise ValueError("parts must be nonempty and uniquely named")
        if not self.units:
            raise ValueError("units must be explicit")
        for part in self.parts:
            part.validate()

    def clone(self):
        return copy.deepcopy(self)

    def cages(self) -> dict[str, QuadCage]:
        self.validate()
        return {part.id: part.cage() for part in self.parts}

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(asdict(self), indent=2, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls([LoopPart(**{**p, "rings": [Ring(**r) for r in p["rings"]]}) for p in data["parts"]], data["units"])
        model.validate()
        return model

    def export_obj(self, path: str | Path):
        lines, offset = [], 1
        for name, cage in self.cages().items():
            lines.append(f"o {name}")
            lines.extend("v " + " ".join(format(x, ".17g") for x in v) for v in cage.vertices)
            lines.extend("f " + " ".join(str(int(i)+offset) for i in q) for q in cage.quads)
            offset += len(cage.vertices)
        Path(path).write_text("\n".join(lines)+"\n", encoding="utf-8")
