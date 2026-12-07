"""Command-line entry points for the MVP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photara-forge",
        description="Reference-conditioned geometry verification for Blender agents",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    random_pick = subparsers.add_parser("randomize-pick", help="Evaluate specified or randomly sampled tabletop goals")
    for name in ("config", "out", "fruit", "palm", "support"):
        random_pick.add_argument("--" + name, required=True)
    locations = random_pick.add_mutually_exclusive_group(required=True)
    locations.add_argument("--bounds", type=float, nargs=4, metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    locations.add_argument("--xy", type=float, nargs=2, action="append", metavar=("X", "Y"),
                           help="Fruit center in world meters; repeat for multiple explicit locations")
    random_pick.add_argument("--approach", type=float, nargs=2, required=True, metavar=("START_S", "END_S"))
    random_pick.add_argument("--seed", type=int, default=42)
    random_pick.add_argument("--samples", type=int, default=4, help="Sample count in addition to the zero-offset baseline")
    random_pick.add_argument("--include-boundary", action="store_true",
                             help="With --bounds, also test corners and edge midpoints")
    random_pick.add_argument("--margin", type=float, default=.01, help="Minimum tabletop footprint margin in meters")
    random_pick.add_argument("--prepare-only", action="store_true")
    random_pick.add_argument("--resume", action="store_true")
    video_sim = subparsers.add_parser("video-sim", help="Run/resume timestamped robot-video replay and StiffGIPC contact simulation")
    video_sim.add_argument("--config", required=True)
    video_sim.add_argument("--out", required=True)
    video_sim.add_argument("--resume", action="store_true")
    from .video_sim.workflow import STAGES as video_stages
    video_sim.add_argument("--until", choices=video_stages)
    video_sim.add_argument("--retry-from", choices=video_stages)
    workflow = subparsers.add_parser('workflow', help='Run/resume serial photo-conditioned scene reconstruction')
    workflow.add_argument('--config', required=True)
    workflow.add_argument('--out', required=True)
    workflow.add_argument('--resume', action='store_true')
    workflow.add_argument('--retry-from', choices=('interpretation', 'perception', 'perception_review',
        'components', 'assembly', 'layout', 'geometry', 'materials', 'lighting', 'acceptance'))
    alternating = subparsers.add_parser("alternating-align", help="Alternate shape refinement and layout repair with scene-level rollback")
    alternating.add_argument("--scene", required=True)
    alternating.add_argument("--reference", required=True)
    alternating.add_argument("--out", required=True)
    alternating.add_argument("--rounds", type=int, default=4)
    alternating.add_argument("--layout-evaluations", type=int, default=60)
    alternating.add_argument("--shape-evaluations", type=int, default=60)
    alternating.add_argument("--patience", type=int, default=2)
    alternating.add_argument("--spatial-weight", type=float, default=10.)
    layout = subparsers.add_parser("layout-align", help="Jointly optimize object transforms against reference views and spatial relations")
    layout.add_argument("--scene", required=True)
    layout.add_argument("--reference", required=True)
    layout.add_argument("--out", required=True)
    layout.add_argument("--max-evaluations", type=int, default=100)
    layout.add_argument("--spatial-weight", type=float, default=10.)
    part_eval = subparsers.add_parser("evaluate-parts", help="Compare reference masks to Blender object IDs")
    part_eval.add_argument("--config", required=True)
    part_eval.add_argument("--out", required=True)
    part_eval.add_argument("--blender", default=None)
    appearance = subparsers.add_parser("appearance-align", help="Initialize typed PBR materials and refine appearance with fixed geometry and camera")
    appearance.add_argument("--config", required=True, help="Part/region appearance JSON with optional agent material assessments")
    appearance.add_argument("--out", required=True, help="New or empty output folder")
    appearance.add_argument("--blender", default=None)
    photo = subparsers.add_parser("prepare-photo", help="Generate SAM 3 / MoGe-3 reference bundle")
    photo.add_argument("--image", required=True)
    photo.add_argument("--out", required=True)
    photo.add_argument("--prompt", required=True)
    photo.add_argument("--moge-checkpoint", required=True)
    photo.add_argument("--sam-checkpoint")
    photo.add_argument("--moge-version", choices=["2", "3"], default="3")
    photo.add_argument("--device", default="cuda")
    photo.add_argument("--part-prompts", default="{}", help="JSON mapping scene part IDs to text prompts")
    photo.add_argument("--instance-index", type=int)
    photo.add_argument("--threshold", type=float, default=0.5)
    photo.add_argument("--max-side", type=int, default=1024)
    photo.add_argument("--resolution-level", type=int, default=9)
    photo.add_argument("--refine-steps", type=int, default=3)
    photo.add_argument("--fov-x", type=float)
    photo.add_argument("--scale-anchor", nargs=4, type=float)
    photo.add_argument("--known-distance-m", type=float)
    photo.add_argument("--inference-python", help="Python executable in a model-compatible environment")
    align = subparsers.add_parser("align-reference", help="Align parameterized scene to a reference bundle")
    align.add_argument("--scene", required=True)
    align.add_argument("--reference", required=True)
    align.add_argument("--out", required=True)
    align.add_argument("--iterations", type=int, default=12)

    visual = subparsers.add_parser("visual-align", help="Multiview visual agent review and bounded editing")
    visual.add_argument("--scene", required=True)
    visual.add_argument("--reference", required=True)
    visual.add_argument("--out", required=True)
    visual.add_argument("--vision-command", required=True, help="JSON argv array; receives request and response file paths")
    visual.add_argument("--search-budget", type=int, default=5, help="Local backtracking candidates per visual proposal (1..16)")
    visual.add_argument("--rounds", type=int, default=6)
    visual.add_argument("--resolution", type=int, default=192)

    demo = subparsers.add_parser("demo", help="Run the synthetic closed-loop mug demo")
    demo.add_argument("--out", default="runs/mug_demo", help="Run output directory")
    demo.add_argument("--iterations", type=int, default=12)
    demo.add_argument("--resolution", type=int, default=128)
    demo.add_argument("--max-candidates", type=int, default=8)
    demo.add_argument("--target-score", type=float, default=0.95)
    demo.add_argument("--patience", type=int, default=2)
    demo.add_argument("--surface-samples", type=int, default=2000)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a scene against a reference bundle")
    evaluate.add_argument("--scene", required=True)
    evaluate.add_argument("--reference", required=True)
    evaluate.add_argument("--out", required=True)
    evaluate.add_argument("--voxel-iou", action="store_true")
    evaluate.add_argument("--surface-samples", type=int, default=4000)

    export_blender = subparsers.add_parser(
        "export-blender", help="Export scene assets and a Blender render script"
    )
    export_blender.add_argument("--scene", required=True)
    export_blender.add_argument("--reference", required=True)
    export_blender.add_argument("--out", required=True)
    export_blender.add_argument("--blender", default=None, help="Blender executable")
    export_blender.add_argument(
        "--run", action="store_true", help="Execute Blender in background mode"
    )

    benchmark = subparsers.add_parser(
        "benchmark", help="Check metric sensitivity on controlled perturbations"
    )
    benchmark.add_argument("--out", default="runs/sensitivity_benchmark")
    benchmark.add_argument("--resolution", type=int, default=96)
    benchmark.add_argument("--surface-samples", type=int, default=1200)

    optimize = subparsers.add_parser(
        "optimize",
        help="Optimize on selected views and validate on explicit held-out views",
    )
    optimize.add_argument("--scene", required=True, help="Parameterized scene JSON")
    optimize.add_argument("--reference", required=True, help="Reference bundle JSON")
    optimize.add_argument("--out", required=True, help="New empty run directory")
    optimize.add_argument(
        "--held-out-views",
        nargs="+",
        required=True,
        metavar="NAME",
        help="Reference view names excluded from optimization and scoring",
    )
    optimize.add_argument("--iterations", type=int, default=8)
    optimize.add_argument("--max-candidates", type=int, default=6)
    optimize.add_argument("--target-score", type=float, default=0.95)
    optimize.add_argument("--patience", type=int, default=2)
    optimize.add_argument("--surface-samples", type=int, default=2000)

    camera_benchmark = subparsers.add_parser(
        "camera-benchmark",
        help="Check metric sensitivity to wrong camera intrinsics/extrinsics",
    )
    camera_benchmark.add_argument(
        "--out", required=True, help="New empty output directory"
    )
    camera_benchmark.add_argument("--resolution", type=int, required=True)
    camera_benchmark.add_argument("--surface-samples", type=int, default=1200)

    colmap_test = subparsers.add_parser(
        "colmap-test",
        help="Build a COLMAP reference bundle and validate a reconstructed mesh",
    )
    colmap_test.add_argument("--colmap", required=True, help="COLMAP sparse/0 directory")
    colmap_test.add_argument("--images", required=True)
    colmap_test.add_argument("--masks", required=True)
    colmap_test.add_argument("--mesh", required=True)
    colmap_test.add_argument("--out", required=True)
    colmap_test.add_argument("--views", type=int, default=12)
    colmap_test.add_argument("--resolution", type=int, default=500)
    colmap_test.add_argument("--decimate-faces", type=int, default=120000)
    colmap_test.add_argument("--blender", default=None)
    colmap_test.add_argument("--no-run", action="store_true")

    colmap_model = subparsers.add_parser(
        "colmap-model",
        help="Generate a visual-hull model from COLMAP poses/masks, then compare",
    )
    colmap_model.add_argument("--colmap", required=True)
    colmap_model.add_argument("--images", required=True)
    colmap_model.add_argument("--masks", required=True)
    colmap_model.add_argument("--out", required=True)
    colmap_model.add_argument("--views", type=int, default=76)
    colmap_model.add_argument("--resolution", type=int, default=400)
    colmap_model.add_argument("--voxel-resolution", type=int, default=128)
    colmap_model.add_argument("--min-mask-views", type=int, default=5)
    colmap_model.add_argument("--smoothing", type=int, default=2)
    colmap_model.add_argument("--max-faces", type=int, default=150000)
    colmap_model.add_argument(
        "--dense-mesh",
        default=None,
        help="Optional dense mesh used only for post-hoc comparison",
    )
    colmap_model.add_argument("--blender", default=None)
    colmap_model.add_argument("--no-run", action="store_true")

    polygon_model = subparsers.add_parser(
        "colmap-polygon-model",
        help="Build a Blender polygon blockout from reference data",
    )
    polygon_model.add_argument("--colmap", required=True)
    polygon_model.add_argument("--images", required=True)
    polygon_model.add_argument("--masks", required=True)
    polygon_model.add_argument("--out", required=True)
    polygon_model.add_argument("--views", type=int, default=76)
    polygon_model.add_argument("--resolution", type=int, default=400)
    polygon_model.add_argument("--min-mask-views", type=int, default=5)
    polygon_model.add_argument(
        "--dense-mesh",
        default=None,
        help="Optional dense mesh used only for post-hoc comparison",
    )
    polygon_model.add_argument("--blender", default=None)
    polygon_model.add_argument("--no-run", action="store_true")
    loops = subparsers.add_parser("fit-loops", help="Fit editable quad ring cages to fixed reference views")
    loops.add_argument("--model", required=True)
    loops.add_argument("--reference", required=True)
    loops.add_argument("--out", required=True)
    loops.add_argument("--iterations", type=int, default=8)
    loops.add_argument("--max-candidates", type=int, default=200)
    loops.add_argument("--held-out-views", nargs="*", default=[])
    loops.add_argument("--sparse-points", help="Explicit sparse Nx3 NPY, never a dense surface")
    loops.add_argument("--sparse-weight", type=float, default=0.0)
    loops.add_argument("--run-blender", action="store_true")
    loops.add_argument("--blender", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "randomize-pick":
        from photara_forge.video_sim.randomize import run_batch
        options = vars(args).copy()
        options.pop("command")
        config_path = options.pop("config")
        result = run_batch(config_path, **options)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["status"] in {"prepared", "validated"} else 1
    if args.command == "video-sim":
        from photara_forge.video_sim import run_video_sim
        result = run_video_sim(args.config, args.out, resume=args.resume,
                               retry_from=args.retry_from, until=args.until)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["status"] in {"passed", "checkpointed"} else (2 if result["status"].startswith("awaiting_") else 1)
    if args.command == 'workflow':
        from photara_forge.workflow import run_workflow
        result = run_workflow(args.config, args.out, resume=args.resume, retry_from=args.retry_from)
        print(json.dumps(result, indent=2))
        return 0 if result['status'] == 'passed' else (2 if result['status'] == 'awaiting_agent' else 1)
    if args.command == "alternating-align":
        from photara_forge.agent.alternating import AlternatingConfig
        from photara_forge.pipeline import align_reference_alternating
        result = align_reference_alternating(args.scene, args.reference, args.out,
            config=AlternatingConfig(rounds=args.rounds, layout_evaluations=args.layout_evaluations,
                shape_evaluations=args.shape_evaluations, patience=args.patience,
                spatial_weight=args.spatial_weight))
        print(json.dumps(result, indent=2))
        return 0 if result['status'] == 'passed' else 1
    if args.command == "layout-align":
        from photara_forge.agent.layout import optimize_layout
        from photara_forge.datasets.fixtures import load_reference_bundle
        from photara_forge.scene.graph import SceneGraph
        _, reference, _, _ = load_reference_bundle(args.reference)
        result = optimize_layout(SceneGraph.load(args.scene), reference, out_dir=args.out,
            max_evaluations=args.max_evaluations, spatial_weight=args.spatial_weight)
        print(json.dumps(result, indent=2))
        return 0 if result['status'] == 'passed' else 1
    if args.command == "evaluate-parts":
        from photara_forge.appearance.parts import run_part_evaluation
        print(json.dumps(run_part_evaluation(args.config, args.out, blender=args.blender), indent=2))
        return 0
    if args.command == "appearance-align":
        from photara_forge.appearance.optimize import run_appearance
        result = run_appearance(args.config, args.out, blender=args.blender)
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "visual-align":
        from photara_forge.agent.visual_loop import run_visual_alignment
        result = run_visual_alignment(args.scene, args.reference, args.out,
            command=json.loads(args.vision_command), rounds=args.rounds, resolution=args.resolution, search_budget=args.search_budget)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "passed" else 1
    if args.command == "prepare-photo":
        from photara_forge.reference.photo import prepare_photo_reference
        options = vars(args).copy()
        options.pop("command")
        image, out = options.pop("image"), options.pop("out")
        options["part_prompts"] = json.loads(options["part_prompts"])
        print(json.dumps(prepare_photo_reference(image, out, **options), indent=2))
        return 0
    if args.command == "align-reference":
        from photara_forge.pipeline import align_reference
        print(json.dumps(align_reference(args.scene, args.reference, args.out, iterations=args.iterations), indent=2))
        return 0
    if args.command == "fit-loops":
        from photara_forge.modeling.loop_fit import FitConfig, fit_loops
        result = fit_loops(args.model, args.reference, args.out,
                           config=FitConfig(iterations=args.iterations, max_candidates=args.max_candidates,
                                            sparse_weight=args.sparse_weight),
                           held_out=args.held_out_views, sparse_path=args.sparse_points,
                           run_blender=args.run_blender, blender_bin=args.blender)
        print(json.dumps({"status": result["status"], "accepted": result["accepted"],
                          "initial_iou": result["initial"]["iou_mean"], "final_iou": result["final"]["iou_mean"],
                          "report": str(Path(args.out)/"report.json")}, indent=2))
        return 0 if result["status"] == "passed" else 1
    if args.command == "demo":
        from photara_forge.pipeline import run_mug_demo

        result = run_mug_demo(
            args.out,
            iterations=args.iterations,
            resolution=args.resolution,
            max_candidates=args.max_candidates,
            target_score=args.target_score,
            patience=args.patience,
            surface_sample_count=args.surface_samples,
        )
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "evaluate":
        from photara_forge.pipeline import evaluate_with_reference

        result = evaluate_with_reference(
            args.scene,
            args.reference,
            args.out,
            include_voxel_iou=args.voxel_iou,
            surface_sample_count=args.surface_samples,
        )
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "export-blender":
        from photara_forge.blender_backend.exporter import export_for_blender
        from photara_forge.datasets.fixtures import load_reference_bundle
        from photara_forge.scene.graph import SceneGraph

        scene = SceneGraph.load(args.scene)
        _, data, _, _ = load_reference_bundle(args.reference)
        cameras = {name: view.camera for name, view in data.items()}
        result = export_for_blender(
            scene,
            cameras,
            args.out,
            blender_bin=args.blender,
            run_blender=args.run,
        )
        if args.run and result.get("status") == "completed":
            from photara_forge.blender_backend.validation import (
                validate_blender_renders,
            )

            result["validation"] = validate_blender_renders(
                Path(args.out) / "blender_out",
                data,
                Path(args.out) / "validation",
            )
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "benchmark":
        from photara_forge.benchmark import run_sensitivity_benchmark

        result = run_sensitivity_benchmark(
            args.out,
            resolution=args.resolution,
            surface_sample_count=args.surface_samples,
        )
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "optimize":
        from photara_forge.experiments import run_heldout_optimization

        result = run_heldout_optimization(
            args.scene,
            args.reference,
            args.out,
            held_out_views=args.held_out_views,
            iterations=args.iterations,
            max_candidates=args.max_candidates,
            target_score=args.target_score,
            patience=args.patience,
            surface_samples=args.surface_samples,
        )
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "camera-benchmark":
        from photara_forge.experiments import run_camera_benchmark

        result = run_camera_benchmark(
            args.out,
            resolution=args.resolution,
            surface_sample_count=args.surface_samples,
        )
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "colmap-test":
        from photara_forge.colmap_pipeline import run_colmap_statue_test

        result = run_colmap_statue_test(
            colmap_dir=args.colmap,
            images_dir=args.images,
            masks_dir=args.masks,
            mesh_path=args.mesh,
            out_dir=args.out,
            max_views=args.views,
            resolution=args.resolution,
            decimate_faces=args.decimate_faces,
            blender_bin=args.blender,
            run_blender=not args.no_run,
        )
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "colmap-model":
        from photara_forge.colmap_model_pipeline import (
            run_colmap_visual_hull_test,
        )

        result = run_colmap_visual_hull_test(
            colmap_dir=args.colmap,
            images_dir=args.images,
            masks_dir=args.masks,
            out_dir=args.out,
            max_views=args.views,
            resolution=args.resolution,
            voxel_resolution=args.voxel_resolution,
            min_mask_views=args.min_mask_views,
            smoothing_iterations=args.smoothing,
            max_faces=args.max_faces,
            dense_mesh_path=args.dense_mesh,
            blender_bin=args.blender,
            run_blender=not args.no_run,
        )
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "colmap-polygon-model":
        from photara_forge.colmap_polygon_pipeline import (
            run_colmap_polygon_model_test,
        )

        result = run_colmap_polygon_model_test(
            colmap_dir=args.colmap,
            images_dir=args.images,
            masks_dir=args.masks,
            out_dir=args.out,
            max_views=args.views,
            resolution=args.resolution,
            min_mask_views=args.min_mask_views,
            dense_mesh_path=args.dense_mesh,
            blender_bin=args.blender,
            run_blender=not args.no_run,
        )
        print(json.dumps(result, indent=2))
        return 0
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
