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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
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
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
