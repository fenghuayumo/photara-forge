"""Closed-loop controller: evaluate, diagnose, repair, accept or roll back."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import trimesh

from photara_forge.agent.repair_policy import propose_geometry_repairs
from photara_forge.evaluator.diagnostics import localize_geometry_errors
from photara_forge.evaluator.mesh_quality import hard_constraint_violations
from photara_forge.evaluator.report import (
    EvaluationOutcome,
    EvaluationReport,
    evaluate_scene,
    score_report,
)
from photara_forge.reference.bundle import LoadedViewData
from photara_forge.run_store import RunStore
from photara_forge.scene.graph import SceneGraph


@dataclass
class ControllerConfig:
    max_iterations: int = 8
    max_candidates_per_iteration: int = 6
    target_score: float = 0.95
    patience: int = 2
    min_improvement: float = 0.0005
    step_fraction: float = 0.15
    require_watertight: bool = True
    max_iou_drop: float = 0.01
    max_part_iou_drop: float = 0.03
    max_depth_mae_regression: float = 0.10
    max_normal_error_regression: float = 3.0
    surface_sample_count: int = 2000
    capture: bool = True
    min_view_iou: float = 0.90
    max_final_depth_error: float = 0.02
    max_final_normal_error: float = 15.0
    max_final_point_error: float = 0.05
    min_geometry_overlap: float = 0.90


@dataclass
class ControllerResult:
    best_scene: SceneGraph
    best_report: EvaluationReport
    best_score: float
    best_version: str
    stop_reason: str
    iterations_run: int
    accepted_count: int
    history: list[dict[str, Any]] = field(default_factory=list)

    acceptance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "acceptance": self.acceptance,
            "best_version": self.best_version,
            "best_score": self.best_score,
            "stop_reason": self.stop_reason,
            "iterations_run": self.iterations_run,
            "accepted_count": self.accepted_count,
            "best_metrics": self.best_report.metrics,
            "diagnostics": localize_geometry_errors(self.best_report),
            "history": self.history,
        }


EvaluateFn = Callable[..., EvaluationOutcome]


class GeometryAgentController:
    def __init__(
        self,
        scene: SceneGraph,
        reference: Mapping[str, LoadedViewData],
        *,
        run_dir: str | Path,
        reference_surface_mesh: trimesh.Trimesh | None = None,
        reference_part_meshes: Mapping[str, trimesh.Trimesh] | None = None,
        config: ControllerConfig | None = None,
        evaluate_fn: EvaluateFn | None = None,
        reference_source: str = "unknown",
    ):
        self.initial_scene = scene.clone()
        self.reference = reference
        self.run_dir = Path(run_dir)
        self.reference_surface_mesh = reference_surface_mesh
        self.reference_part_meshes = reference_part_meshes
        self.config = config or ControllerConfig()
        self.evaluate_fn = evaluate_fn or evaluate_scene
        self.reference_source = reference_source
        self.store = RunStore(self.run_dir)
        self.pixel_to_world = self._estimate_pixel_to_world()

    def run(self) -> ControllerResult:
        current = self.initial_scene
        if current.version == 0 and self.store.version_exists(0):
            current.version = self.store.next_version_number()
        if self.store.version_exists(current.version):
            current.version = self.store.next_version_number()
        current.parent_version = None
        initial_outcome = self._evaluate(current)
        initial_score = score_report(initial_outcome.report)
        if not np.isfinite(initial_score):
            raise ValueError("initial score is not finite")
        current_report = initial_outcome.report
        current_report.scene_version = current.version_label
        self.store.snapshot(
            current,
            current_report,
            initial_score,
            renders=initial_outcome.renders,
            overlays=initial_outcome.overlays,
            tag="initial",
            accepted=True,
        )
        best_scene = current.clone()
        best_report = current_report
        best_score = initial_score
        best_version = current.version_label
        patience = 0
        stop_reason = "max_iterations"
        iterations_run = 0
        accepted_count = 0

        for iteration in range(1, self.config.max_iterations + 1):
            iterations_run = iteration
            if best_score >= self.config.target_score and self._acceptance(best_scene, best_report)["passed"]:
                stop_reason = "target_reached"
                break
            proposals = propose_geometry_repairs(
                best_scene,
                best_report,
                max_candidates=self.config.max_candidates_per_iteration,
                step_fraction=self.config.step_fraction * (0.5 ** patience),
                pixel_to_world=self.pixel_to_world,
            )
            if not proposals:
                stop_reason = "no_repair_candidates"
                break

            evaluated: list[dict[str, Any]] = []
            for proposal in proposals:
                candidate_id = f"it{iteration:03d}_{proposal.candidate_id}"
                candidate = best_scene.clone()
                candidate.metadata["candidate_id"] = candidate_id
                candidate.metadata["parent_version"] = best_version
                try:
                    candidate.set_parameter(
                        proposal.part_id, proposal.key, proposal.proposed_value
                    )
                except Exception as exc:
                    record = self._candidate_record(
                        candidate_id,
                        proposal,
                        best_report,
                        None,
                        best_version,
                        decision="rejected",
                        reason=f"parameter update failed: {exc}",
                    )
                    self.store.record_candidate(record)
                    continue

                try:
                    outcome = self._evaluate(candidate)
                    candidate_score = score_report(outcome.report)
                    violations = self._hard_violations(candidate, outcome.report)
                    if not np.isfinite(candidate_score):
                        raise ValueError("candidate score is not finite")
                except Exception as exc:
                    record = self._candidate_record(
                        candidate_id, proposal, best_report, None, best_version,
                        decision="rejected", reason=f"candidate evaluation failed: {exc}",
                    )
                    self.store.record_candidate(record)
                    continue
                eligible, reason = self._judge(
                    best_report, outcome.report, violations, best_score, candidate_score
                )
                evaluated.append(
                    {
                        "candidate_id": candidate_id,
                        "proposal": proposal,
                        "scene": candidate,
                        "outcome": outcome,
                        "score": candidate_score,
                        "violations": violations,
                        "eligible": eligible,
                        "reason": reason,
                    }
                )

            eligible = [item for item in evaluated if item["eligible"]]
            winner = max(eligible, key=lambda item: item["score"]) if eligible else None
            for item in evaluated:
                proposal = item["proposal"]
                is_winner = item is winner
                decision = "accepted" if is_winner else "rejected"
                if not is_winner:
                    if item["eligible"]:
                        reason = f"superseded by {winner['candidate_id']}"
                    else:
                        reason = item["reason"]
                else:
                    reason = item["reason"]
                record = self._candidate_record(
                    item["candidate_id"],
                    proposal,
                    best_report,
                    item["outcome"].report,
                    best_version,
                    decision=decision,
                    reason=reason,
                    constraint_violations=item["violations"],
                    score_before=best_score,
                    score_after=item["score"],
                )
                self.store.record_candidate(
                    record, scene=item["scene"], report=item["outcome"].report
                )

            if winner is not None:
                current = winner["scene"]
                current.version = self.store.next_version_number()
                current.parent_version = int(best_version[1:])
                current_report = winner["outcome"].report
                current_report.scene_version = current.version_label
                best_scene = current.clone()
                best_report = current_report
                best_score = winner["score"]
                best_version = current.version_label
                accepted_count += 1
                patience = 0
                self.store.snapshot(
                    current,
                    current_report,
                    best_score,
                    renders=winner["outcome"].renders,
                    overlays=winner["outcome"].overlays,
                    tag=f"accepted_{winner['candidate_id']}",
                    accepted=True,
                )
            else:
                patience += 1
                # Explicit rollback to the historical best scene.
                current = best_scene.clone()
                if patience >= self.config.patience:
                    stop_reason = "no_improvement"
                    break
        else:
            stop_reason = "max_iterations"

        if best_score >= self.config.target_score and self._acceptance(best_scene, best_report)["passed"]:
            stop_reason = "target_reached"

        result = ControllerResult(
            best_scene=best_scene,
            best_report=best_report,
            best_score=best_score,
            best_version=best_version,
            stop_reason=stop_reason,
            iterations_run=iterations_run,
            accepted_count=accepted_count,
            acceptance=self._acceptance(best_scene, best_report),
            history=self.store.read_json(self.run_dir / "history.json", []),
        )
        self.store.write_json(self.run_dir / "controller_result.json", result.to_dict())
        return result

    def _evaluate(self, scene: SceneGraph) -> EvaluationOutcome:
        return self.evaluate_fn(
            scene,
            self.reference,
            reference_surface_mesh=self.reference_surface_mesh,
            reference_part_meshes=self.reference_part_meshes,
            surface_sample_count=self.config.surface_sample_count,
            capture=self.config.capture,
            reference_source=self.reference_source,
        )

    def _acceptance(self, scene, report):
        failures = self._hard_violations(scene, report)
        checks = {}
        def check(name, value, threshold, minimum=False):
            passed = value is not None and np.isfinite(value) and (value >= threshold if minimum else value <= threshold)
            checks[name] = {"value": value, "threshold": threshold, "passed": bool(passed)}
            if not passed:
                failures.append(name)
        check("silhouette_iou_min", report.metrics.get("silhouette_iou_min"), self.config.min_view_iou, True)
        if any(v.depth is not None for v in self.reference.values()):
            check("depth_mae_normalized", report.metrics.get("depth_mae_normalized"), self.config.max_final_depth_error)
        if any(v.normal is not None for v in self.reference.values()):
            check("normal_angular_error", report.metrics.get("normal_angular_error"), self.config.max_final_normal_error)
        if any(v.points_camera is not None for v in self.reference.values()):
            check("visible_point_distance_normalized", report.metrics.get("visible_point_distance_normalized"), self.config.max_final_point_error)
            check("geometry_overlap_fraction", report.metrics.get("geometry_overlap_fraction"), self.config.min_geometry_overlap, True)
        records = {item["view"]: item for item in report.per_view}
        for name, view in self.reference.items():
            record = records.get(name, {})
            check(f"{name}:silhouette_iou", record.get("silhouette_iou"), self.config.min_view_iou, True)
            if view.depth is not None:
                depth = record.get("depth") or {}
                check(f"{name}:depth", depth.get("mae_normalized"), self.config.max_final_depth_error)
                expected = int((view.mask & np.isfinite(view.depth)).sum())
                coverage = depth.get("valid_pixels", 0) / expected if expected else None
                check(f"{name}:depth_coverage", coverage, self.config.min_geometry_overlap, True)
            if view.normal is not None:
                normal = record.get("normal") or {}
                check(f"{name}:normal", normal.get("mean_degrees"), self.config.max_final_normal_error)
        return {"passed": not failures, "failures": sorted(set(failures)), "checks": checks,
                "scope": "available reference observations; hidden geometry is not certified"}

    def _estimate_pixel_to_world(self) -> float:
        scales = []
        for view in self.reference.values():
            if view.depth is None:
                continue
            valid = np.isfinite(view.depth) & view.mask
            if valid.any():
                depth = float(np.median(view.depth[valid]))
                scales.append(depth / view.camera.fy)
        return float(np.mean(scales)) if scales else 0.0025

    def _hard_violations(
        self, scene: SceneGraph, report: EvaluationReport
    ) -> list[str]:
        violations = scene.validate()
        if scene.spatial_constraints or scene.metadata.get('required_supports'):
            spatial = report.spatial
            if spatial.get("status") != "passed":
                violations.append("spatial_constraints_not_passed")
                violations.extend(
                    "spatial:" + item["name"] + ":" + item["status"]
                    for item in spatial.get("constraints", [])
                    if item["status"] != "passed"
                )
        violations.extend(
            hard_constraint_violations(
                report.mesh_checks,
                require_watertight=self.config.require_watertight,
            )
        )
        return sorted(set(violations))

    def _judge(
        self,
        best: EvaluationReport,
        candidate: EvaluationReport,
        violations: list[str],
        best_score: float,
        candidate_score: float,
        *,
        require_improvement: bool = True,
    ) -> tuple[bool, str]:
        if not np.isfinite(candidate_score):
            return False, "nonfinite candidate score"
        for key, value in candidate.metrics.items():
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                return False, f"nonfinite metric: {key}"
        for key in ("depth_mae_normalized", "normal_angular_error", "visible_point_distance_normalized"):
            if best.metrics.get(key) is not None and candidate.metrics.get(key) is None:
                return False, f"required metric disappeared: {key}"
        if violations:
            return False, "hard constraints violated: " + ", ".join(violations)
        best_metrics = best.metrics
        candidate_metrics = candidate.metrics

        best_iou = best_metrics.get("silhouette_iou_mean")
        candidate_iou = candidate_metrics.get("silhouette_iou_mean")
        if (
            best_iou is not None
            and candidate_iou is not None
            and candidate_iou < best_iou - self.config.max_iou_drop
        ):
            return False, f"silhouette IoU regressed ({candidate_iou:.4f} < {best_iou:.4f})"

        best_part = best_metrics.get("part_iou_mean")
        candidate_part = candidate_metrics.get("part_iou_mean")
        if (
            best_part is not None
            and candidate_part is not None
            and candidate_part < best_part - self.config.max_part_iou_drop
        ):
            return False, f"part IoU regressed ({candidate_part:.4f} < {best_part:.4f})"

        best_depth = best_metrics.get("depth_mae_normalized")
        candidate_depth = candidate_metrics.get("depth_mae_normalized")
        if best_depth is not None and candidate_depth is not None:
            allowed = best_depth * (1.0 + self.config.max_depth_mae_regression) + 1e-9
            if candidate_depth > allowed:
                return (
                    False,
                    f"normalized depth MAE regressed ({candidate_depth:.4f} > {allowed:.4f})",
                )

        best_normal = best_metrics.get("normal_angular_error")
        candidate_normal = candidate_metrics.get("normal_angular_error")
        if best_normal is not None and candidate_normal is not None:
            allowed = best_normal + self.config.max_normal_error_regression
            if candidate_normal > allowed:
                return (
                    False,
                    f"normal error regressed ({candidate_normal:.2f} > {allowed:.2f} deg)",
                )

        if require_improvement and candidate_score < best_score + self.config.min_improvement:
            return (
                False,
                f"insufficient improvement ({candidate_score:.4f} vs {best_score:.4f})",
            )
        return (
            True,
            f"accepted: score {best_score:.4f} -> {candidate_score:.4f}",
        )

    def _candidate_record(
        self,
        candidate_id: str,
        proposal,
        best_report: EvaluationReport,
        candidate_report: EvaluationReport | None,
        parent_version: str,
        *,
        decision: str,
        reason: str,
        constraint_violations: list[str] | None = None,
        score_before: float | None = None,
        score_after: float | None = None,
    ) -> dict[str, Any]:
        return {
            "candidate_id": candidate_id,
            "parent_version": parent_version,
            "operation": "set_parameter",
            "part_id": proposal.part_id,
            "parameter": proposal.key,
            "parameters_before": {proposal.key: proposal.current_value},
            "parameters_after": {proposal.key: proposal.proposed_value},
            "metrics_before": best_report.metrics,
            "metrics_after": candidate_report.metrics if candidate_report else None,
            "score_before": score_before,
            "score_after": score_after,
            "constraint_violations": constraint_violations or [],
            "execution_status": "success" if candidate_report else "failed",
            "decision": decision,
            "decision_reason": reason,
            "proposal_reason": proposal.reason,
        }
