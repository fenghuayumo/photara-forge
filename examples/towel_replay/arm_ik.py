"""Retarget the calibrated seven-joint right arm without redefining its link offsets."""

from xml.etree import ElementTree
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class ArmIK:
    def __init__(self, names, joint_names, urdf, use_waist=False, side="right"):
        root = ElementTree.fromstring(urdf)
        joint = {item.get("name"): item for item in root.findall("joint")}
        arm_indices = np.arange(22, 29) if side == "right" else np.arange(15, 22)
        self.indices = np.r_[12:15, arm_indices] if use_waist else arm_indices
        n_waist = 3 if use_waist else 0
        listed_names = list(names)
        attached = {}
        for item in joint.values():
            parent = item.find("parent").get("link")
            child = item.find("child").get("link")
            attached.setdefault(parent, []).append(child)

        def descendants(origin):
            remaining = list(attached.get(origin, []))
            out = []
            while remaining:
                current = remaining.pop()
                if current in listed_names:
                    out.append(listed_names.index(current))
                remaining.extend(attached.get(current, []))
            return out

        right = [joint[joint_names[i]] for i in self.indices]
        self.affected = [
            descendants(item.find("child").get("link")) if k < n_waist else []
            for k, item in enumerate(right)
        ]
        self.weights = np.full(len(right), 0.0003)
        self.weights[:n_waist] = 0.0014
        self.n = len(right)
        self.link_ids = [list(names).index(z.find("child").get("link")) for z in right]
        self.axes = [np.fromstring(z.find("axis").get("xyz"), sep=" ") for z in right]
        self.limits = np.array(
            [
                [float(z.find("limit").get(k)) for z in right]
                for k in ("lower", "upper", "velocity")
            ]
        )
        self.palm = list(names).index(f"{side}_dex1_base_link")
        self.fingers = [
            list(names).index(f"{side}_dex1_finger_link_{i}") for i in (1, 2)
        ]

    def solve(self, links, recorded, wrist, prior=None, angle_weight=0.08):
        current = links[self.palm]
        prior = np.zeros(self.n) if prior is None else prior
        lo, hi = self.limits[:2] - recorded

        def forward(delta, write=False):
            motion = np.eye(4)
            out = links.copy() if write else None
            origin = []
            axes = []
            for j, local, da, children in zip(
                self.link_ids, self.axes, delta, self.affected
            ):
                K = motion @ links[j]
                p = K[:3, 3]
                axis = K[:3, :3] @ local
                R = Rotation.from_rotvec(axis * da).as_matrix()
                step = np.eye(4)
                step[:3, :3] = R
                step[:3, 3] = p - R @ p
                motion = step @ motion
                axes.append(axis)
                origin.append(p)
                if write:
                    out[j] = motion @ links[j]
                    if children:
                        out[children] = motion @ links[children]
            final = motion @ current
            trans = final[:3, 3] - wrist[:3, 3]
            angular = Rotation.from_matrix(final[:3, :3] @ wrist[:3, :3].T).as_rotvec()
            residual = np.r_[
                trans,
                angle_weight * angular,
                self.weights * delta,
                0.00015 * (delta - prior),
            ]
            if write:
                out[[self.palm, *self.fingers]] = (
                    motion @ links[[self.palm, *self.fingers]]
                )
                return out, np.linalg.norm(trans), np.linalg.norm(angular)
            J = np.vstack(
                [
                    np.cross(axes, final[:3, 3] - origin).T,
                    angle_weight * np.asarray(axes).T,
                    np.diag(self.weights),
                    0.00015 * np.eye(self.n),
                ]
            )
            return residual, J

        sol = least_squares(
            lambda x: forward(x)[0],
            np.clip(prior, lo + 1.0e-9, hi - 1.0e-9),
            jac=lambda x: forward(x)[1],
            bounds=(lo, hi),
            max_nfev=45,
            gtol=1.0e-10,
        )
        out, distance, angle = forward(sol.x, True)
        return out, recorded + sol.x, sol.x, distance, angle
