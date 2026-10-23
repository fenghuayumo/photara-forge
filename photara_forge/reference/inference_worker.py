"""Optional isolated perception worker: run with a model-compatible Python."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from photara_forge.reference.photo import infer_models


def main():
    root = Path(sys.argv[1])
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    with Image.open(root / "image.png") as image:
        rgb = np.array(image.convert("RGB"))
    target, parts, geometry = infer_models(rgb, **config)
    arrays = {"target_masks": target.masks, "target_scores": target.scores,
              "depth": geometry.depth, "points": geometry.points_camera,
              "intrinsics": geometry.intrinsics,
              "valid": geometry.valid_mask if geometry.valid_mask is not None else np.isfinite(geometry.depth)}
    if geometry.normal is not None:
        arrays["normal"] = geometry.normal
    for name, part in parts.items():
        arrays[f"part_{name}_masks"], arrays[f"part_{name}_scores"] = part.masks, part.scores
    np.savez_compressed(root / "predictions.npz", **arrays)
    (root / "metadata.json").write_text(json.dumps({"target": target.metadata,
        "parts": {name: part.metadata for name, part in parts.items()}, "geometry": geometry.metadata}), encoding="utf-8")


if __name__ == "__main__":
    main()
