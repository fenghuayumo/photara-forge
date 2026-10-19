import json

import cv2
import numpy as np
import pytest

from photara_forge.modeling.edge_loops import Ring, LoopPart, LoopModel
from photara_forge.modeling.loop_fit import FitConfig, fit_loops, topology_report
from photara_forge.reference.bundle import ReferenceBundle, ReferenceView
from photara_forge.reference.camera import Camera
from photara_forge.renderer.software import render_meshes


def model(radius=0.2):
    return LoopModel([LoopPart("body", [Ring([0,0,float(z)], [radius,0.2]) for z in np.linspace(-.3,.3,5)], sides=16,
                               bounds={f"{i}.radius_x": [0.15,0.35] for i in range(5)},
                               parameter_groups={"width": [f"{i}.radius_x" for i in range(5)]})], "m")


def fixture(tmp_path):
    truth = model()
    views = []
    for name, position in (("front", (0,-2,0.2)), ("side", (2,0,0.2)), ("oblique", (1,-2,0.7))):
        camera = Camera.from_look_at(name, position, [0,0,0], width=48, height=48)
        render = render_meshes({"body": truth.parts[0].cage().triangles()}, camera)
        cv2.imwrite(str(tmp_path/f"{name}.png"), render.mask.astype(np.uint8)*255)
        views.append(ReferenceView(camera, mask_path=f"{name}.png", part_mask_paths={"body": f"{name}.png"}))
    bundle = ReferenceBundle(views, units="m", surface_mesh_path="DO_NOT_READ.obj")
    bundle.save(tmp_path/"bundle.json")
    start = model(0.28)
    start.save(tmp_path/"model.json")
    return tmp_path/"model.json", tmp_path/"bundle.json"


@pytest.mark.parametrize("sides", [8,16,24])
def test_ring_cap_quads_are_closed_consistent(sides):
    part = model().parts[0]
    part.sides = sides
    cage = part.cage()
    assert cage.quads.shape[1] == 4
    assert cage.triangles().is_watertight
    assert cage.triangles().is_winding_consistent
    assert cage.triangles().volume > 0
    assert cage.quality()["max_warp_degrees"] < 1e-5


def test_edit_protection_bounds_order(tmp_path):
    part = model().parts[0]
    with pytest.raises(ValueError):
        part.set_value("0.radius_y", .3)
    with pytest.raises(ValueError):
        part.set_value("0.radius_x", 3)
    part.rings.reverse()
    with pytest.raises(ValueError, match="increase"):
        part.cage()


def test_fit_improves_preserves_cameras_and_exports_quads(tmp_path):
    start, reference = fixture(tmp_path)
    original = reference.read_bytes()
    out = tmp_path/"run"
    result = fit_loops(start, reference, out,
                       config=FitConfig(iterations=5, step_fraction=.2), held_out=["side"])
    assert result["final"]["iou_mean"] > result["initial"]["iou_mean"]
    assert result["accepted"] > 0
    assert result["final"]["passed"]
    assert any(h["accepted"] and h["key"] == "group:width" for h in result["history"])
    assert result["final"]["topology"]["passed"]
    assert reference.read_bytes() == original
    assert result["provenance"]["optimization_views"] == ["front", "oblique"]
    assert all(r["view"] != "side" for h in result["history"] if "metrics" in h for r in h["metrics"]["per_view"])
    assert len(result["held_out"]["final"]["per_view"]) == 1
    lines = (out/"base_cage.obj").read_text().splitlines()
    assert all(len(line.split()) == 5 for line in lines if line.startswith("f "))
    loaded = LoopModel.load(out/"model.json")
    assert loaded.cages()["body"].quads.tolist() == model().cages()["body"].quads.tolist()
    assert (out/"build_blend.py").is_file()
    assert original == reference.read_bytes()
    assert json.loads((out/"report.json").read_text())["final"] == result["final"]


def test_quality_failure_and_preflight_leave_no_output(tmp_path):
    start, reference = fixture(tmp_path)
    out = tmp_path/"run"
    with pytest.raises(ValueError, match="topology"):
        fit_loops(start, reference, out, config=FitConfig(max_edge_ratio=1.01))
    assert not out.exists()
    changed = model()
    changed.units = "arbitrary"
    changed.save(start)
    with pytest.raises(ValueError, match="units"):
        fit_loops(start, reference, out)
    assert not out.exists()


def test_budget_and_stale_directory(tmp_path):
    start, reference = fixture(tmp_path)
    out = tmp_path/"run"
    result = fit_loops(start, reference, out, config=FitConfig(max_candidates=1))
    assert result["evaluated"] <= 1
    with pytest.raises(ValueError, match="empty"):
        fit_loops(start, reference, out)


def test_sparse_prior_explicit_and_no_holdout_leakage(tmp_path):
    start, reference = fixture(tmp_path)
    points = tmp_path/"points.npy"
    np.save(points, np.array([[0,0,0],[.2,.1,.2]]))
    with pytest.raises(ValueError, match="leakage"):
        fit_loops(start, reference, tmp_path/"out", sparse_path=points, held_out=["side"])
    result = fit_loops(start, reference, tmp_path/"out", sparse_path=points,
                       config=FitConfig(iterations=0, sparse_weight=.01))
    assert result["initial"]["sparse_vertex_distance_normalized"] is not None


def test_rejection_never_changes_best(tmp_path):
    start, reference = fixture(tmp_path)
    result = fit_loops(start, reference, tmp_path/"out",
                       config=FitConfig(iterations=1, min_improvement=10))
    assert result["accepted"] == 0
    assert result["final"]["objective"] == result["initial"]["objective"]
    assert not any(h["accepted"] for h in result["history"])


def test_cli_double_gate_exit_codes(tmp_path, capsys):
    from photara_forge.cli import main
    start, reference = fixture(tmp_path)
    args = ["fit-loops", "--model", str(start), "--reference", str(reference)]
    assert main(args+["--out", str(tmp_path/"zero"), "--iterations", "0"]) == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["status"] == "needs_refinement"
    assert main(args+["--out", str(tmp_path/"improved"), "--iterations", "8"]) == 0
    passed = json.loads(capsys.readouterr().out)
    assert passed["status"] == "passed"


def test_invalid_group_cannot_edit_protected_or_negative_ring():
    part = model().parts[0]
    part.parameter_groups["bad"] = ["0.radius_y"]
    with pytest.raises(ValueError, match="editable"):
        part.validate()
    with pytest.raises(ValueError, match="index"):
        part.value("-1.radius_x")
