"""URDF FK, including mimic and prismatic joints; no robot-name assumptions."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def xyz(text, default="0 0 0"):
    value = np.fromstring(text or default, sep=" ")
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError("URDF xyz/rpy/axis must contain three finite numbers")
    return value


@dataclass
class Joint:
    name: str
    parent: str
    child: str
    kind: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    mimic: tuple[str, float, float] | None


class RobotModel:
    def __init__(self, path):
        root = ET.parse(Path(path)).getroot()
        self.links = [link.attrib["name"] for link in root.findall("link")]
        self.joints = {}
        children = set()
        for item in root.findall("joint"):
            name, kind = item.attrib["name"], item.attrib["type"]
            if kind not in {"fixed", "revolute", "continuous", "prismatic"}:
                raise ValueError(f"Unsupported URDF joint type: {kind}")
            origin = np.eye(4)
            tag = item.find("origin")
            if tag is not None:
                origin[:3, 3] = xyz(tag.get("xyz"))
                origin[:3, :3] = Rotation.from_euler("xyz", xyz(tag.get("rpy"))).as_matrix()
            axis_tag = item.find("axis")
            axis = xyz(axis_tag.get("xyz") if axis_tag is not None else "1 0 0")
            if np.linalg.norm(axis) < 1e-12:
                raise ValueError(f"Zero axis: {name}")
            axis /= np.linalg.norm(axis)
            limit = item.find("limit")
            lower = float(limit.get("lower", "-inf")) if limit is not None else -np.inf
            upper = float(limit.get("upper", "inf")) if limit is not None else np.inf
            tag = item.find("mimic")
            mimic = (tag.get("joint"), float(tag.get("multiplier", 1)), float(tag.get("offset", 0))) if tag is not None else None
            parent, child = item.find("parent").get("link"), item.find("child").get("link")
            if name in self.joints or child in children or parent not in self.links or child not in self.links:
                raise ValueError(f"Invalid URDF tree at {name}")
            self.joints[name] = Joint(name, parent, child, kind, origin, axis, lower, upper, mimic)
            children.add(child)
        roots = set(self.links) - children
        if len(roots) != 1:
            raise ValueError("URDF must have one root link")
        self.root = roots.pop()
        self.ordered = []
        known = {self.root}
        remaining = list(self.joints.values())
        while remaining:
            ready = [joint for joint in remaining if joint.parent in known]
            if not ready:
                raise ValueError("Disconnected/cyclic URDF")
            for joint in ready:
                self.ordered.append(joint)
                known.add(joint.child)
                remaining.remove(joint)
        self.active_names = [j.name for j in self.ordered if j.kind != "fixed" and j.mimic is None]

    def joint_values(self, q):
        values = {name: float(v) for name, v in q.items()}
        resolving = set()

        def value(name):
            if name in resolving:
                raise ValueError("Cyclic mimic joints")
            joint = self.joints[name]
            if joint.mimic:
                resolving.add(name)
                source, multiplier, offset = joint.mimic
                result = value(source) * multiplier + offset
                resolving.remove(name)
                values[name] = result
            elif joint.kind == "fixed":
                result = 0.
            elif name not in values:
                raise ValueError(f"Missing measured joint: {name}")
            else:
                result = values[name]
            if not np.isfinite(result):
                raise ValueError(f"Nonfinite joint {name}")
            return result

        return {name: value(name) for name in self.joints}

    def fk(self, q, base=None):
        values = self.joint_values(q)
        links = {self.root: np.eye(4) if base is None else np.asarray(base).copy()}
        for joint in self.ordered:
            motion = np.eye(4)
            if joint.kind == "prismatic":
                motion[:3, 3] = joint.axis * values[joint.name]
            elif joint.kind in {"revolute", "continuous"}:
                motion[:3, :3] = Rotation.from_rotvec(joint.axis * values[joint.name]).as_matrix()
            links[joint.child] = links[joint.parent] @ joint.origin @ motion
        return links

    def limits(self, names):
        for name in names:
            if name not in self.active_names:
                raise ValueError(f"IK may only change active non-mimic joints: {name}")
        return (np.array([self.joints[n].lower for n in names]),
                np.array([self.joints[n].upper for n in names]))

    def serialized(self):
        return [{"name": j.name, "child": j.child, "kind": j.kind,
                 "origin": j.origin.tolist(), "axis": j.axis.tolist(), "mimic": j.mimic}
                for j in self.ordered]
