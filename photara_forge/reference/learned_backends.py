"""Lazy adapters to the official SAM 3 and MoGe-3 inference APIs.

Heavy dependencies are deliberately optional. Importing the core package does
not import torch, download weights, or allocate GPU memory.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from photara_forge.reference.monocular_geometry import MonocularGeometry


def as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


@dataclass
class SegmentationResult:
    masks: np.ndarray  # N,H,W, never the MoGe geometry-validity mask
    scores: np.ndarray  # N instance scores, not per-pixel confidence
    metadata: dict[str, Any] = field(default_factory=dict)


class SegmentationBackend(Protocol):
    def segment(self, rgb: np.ndarray, prompt: str) -> SegmentationResult: ...


class Sam3Backend:
    def __init__(self, checkpoint: str | None = None, *, device: str = "cuda",
                 threshold: float = 0.5):
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("SAM threshold must be in [0, 1]")
        self.checkpoint, self.device, self.threshold = checkpoint, device, threshold
        self._processor = self._model = None
        self._rgb = self._state = None

    def segment(self, rgb: np.ndarray, prompt: str) -> SegmentationResult:
        if not prompt.strip():
            raise ValueError("segmentation prompt must not be empty")
        try:
            import torch
            from PIL import Image
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as exc:
            raise RuntimeError("SAM 3 is not available. Install the official facebookresearch/sam3 "
                               "package in the inference environment; see README.md.") from exc
        if self._processor is None:
            kwargs = {"device": self.device}
            if self.checkpoint is not None:
                kwargs.update(checkpoint_path=self.checkpoint, load_from_HF=False)
            self._model = build_sam3_image_model(**kwargs).eval()
            self._processor = Sam3Processor(self._model, device=self.device,
                                           confidence_threshold=self.threshold)
        with torch.inference_mode(), (torch.autocast("cuda", dtype=torch.bfloat16) if self.device.startswith("cuda") else nullcontext()):
            if self._rgb is not rgb:
                self._state = self._processor.set_image(Image.fromarray(rgb))
                self._rgb = rgb
            self._processor.reset_all_prompts(self._state)
            result = self._processor.set_text_prompt(state=self._state, prompt=prompt)
        masks = as_numpy(result["masks"])
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        return SegmentationResult(masks=masks > 0.5, scores=as_numpy(result["scores"]).reshape(-1),
                                  metadata={"model": "sam3", "checkpoint": self.checkpoint or "official-HF",
                                            "prompt": prompt, "threshold": self.threshold})

    def close(self) -> None:
        if self._model is None:
            return
        self._processor = self._model = self._rgb = self._state = None
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class MoGe3Backend:
    def __init__(self, checkpoint: str, *, device: str = "cuda", resolution_level: int = 9,
                 refine_steps: int = 3, fov_x: float | None = None):
        if not checkpoint:
            raise ValueError("MoGe-3 requires an explicit checkpoint or HF model ID")
        if not 0 <= resolution_level <= 9 or refine_steps < 0:
            raise ValueError("invalid MoGe resolution level or refinement count")
        if fov_x is not None and (not np.isfinite(fov_x) or not 0 < fov_x < 180):
            raise ValueError("fov_x must be between 0 and 180 degrees")
        self.checkpoint, self.device = checkpoint, device
        self.resolution_level, self.refine_steps, self.fov_x = resolution_level, refine_steps, fov_x
        self._model = None

    def estimate(self, rgb: np.ndarray) -> MonocularGeometry:
        try:
            import torch
            from moge.model.v3 import MoGeModel
        except ImportError as exc:
            raise RuntimeError("MoGe-3 is not available. Install the official microsoft/MoGe "
                               "package and its GPU dependencies; see README.md.") from exc
        if self._model is None:
            self._model = MoGeModel.from_pretrained(self.checkpoint).to(self.device).eval()
        image = torch.from_numpy(np.ascontiguousarray(rgb)).to(
            device=self.device, dtype=torch.float32).permute(2, 0, 1) / 255.0
        with torch.inference_mode():
            result = self._model.infer(image, resolution_level=self.resolution_level,
                                       refine_steps=self.refine_steps, fov_x=self.fov_x)
        return MonocularGeometry(
            depth=as_numpy(result["depth"]), points_camera=as_numpy(result["points"]),
            valid_mask=as_numpy(result["mask"]).astype(bool) if "mask" in result else None,
            normal=as_numpy(result["normal"]) if "normal" in result else None,
            intrinsics=as_numpy(result["intrinsics"]), model_name="MoGe", model_version="3",
            scale_is_metric=True,
            metadata={"checkpoint": self.checkpoint, "intrinsics_normalized": True,
                      "pixel_centres": "half-pixel", "resolution_level": self.resolution_level,
                      "refine_steps": self.refine_steps, "fov_x": self.fov_x,
                      "confidence_available": False, "pose_estimated": False})


class MoGe2Backend(MoGe3Backend):
    """MoGe 2 inference without the MoGe 3 sparse-refinement dependency."""

    def estimate(self, rgb: np.ndarray) -> MonocularGeometry:
        import torch
        from moge.model.v2 import MoGeModel
        # SAM enables TF32 globally; projection checks require full matmul precision.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if self._model is None:
            self._model = MoGeModel.from_pretrained(self.checkpoint).to(self.device).eval()
        image = torch.from_numpy(np.ascontiguousarray(rgb)).to(
            device=self.device, dtype=torch.float32).permute(2, 0, 1) / 255.0
        with torch.inference_mode():
            result = self._model.infer(image, resolution_level=self.resolution_level,
                                      fov_x=self.fov_x, use_fp16=False)
        return MonocularGeometry(
            depth=as_numpy(result["depth"]), points_camera=as_numpy(result["points"]),
            valid_mask=as_numpy(result["mask"]).astype(bool) if "mask" in result else None,
            normal=as_numpy(result["normal"]) if "normal" in result else None,
            intrinsics=as_numpy(result["intrinsics"]), model_name="MoGe", model_version="2",
            scale_is_metric=True,
            metadata={"checkpoint": self.checkpoint, "intrinsics_normalized": True,
                      "pixel_centres": "half-pixel", "resolution_level": self.resolution_level,
                      "confidence_available": False, "pose_estimated": False})
