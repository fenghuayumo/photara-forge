"""Full animation rendering with verified temporal history and optional DLSS5.

Called only inside Blender. Temporary PNG/guide captures are not deliverables;
MP4 encoding is checked by frame count and a full decoder pass.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from .io import write_json


def render_cameras(c, reference_dir, directory):
    import bpy
    from .blender_worker import configure_camera
    s = bpy.context.scene
    spec = c.get("render", {})
    executable = shutil.which(c.get("runtime", {}).get("ffmpeg", "ffmpeg"))
    probe = shutil.which(c.get("runtime", {}).get("ffprobe", "ffprobe"))
    if not executable or not probe:
        raise ValueError("FFmpeg and ffprobe are required for MP4 output")
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == "OPTIX"
    if not any(d.use for d in prefs.devices):
        raise ValueError("An OptiX-capable NVIDIA GPU is required; no silent CPU fallback")
    if not hasattr(s.cycles, "use_optix_temporal_denoising"):
        raise ValueError("This Blender build does not support OptiX temporal denoising")
    s.render.engine = "CYCLES"
    s.cycles.device = "GPU"
    s.cycles.samples = spec.get("samples", 32)
    s.cycles.use_adaptive_sampling = False
    s.cycles.use_denoising = True
    s.cycles.denoiser = "OPTIX"
    s.cycles.denoising_use_gpu = True
    s.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    s.cycles.use_optix_temporal_denoising = True
    s.cycles.use_animated_seed = True
    if hasattr(s.cycles, "denoising_upscale_quality"):
        s.cycles.denoising_upscale_quality = "NONE"
    s.render.use_motion_blur = False
    s.render.use_persistent_data = True
    s.render.use_border = False
    s.render.use_sequencer = False
    s.render.use_multiview = False
    s.frame_step = 1
    # A saved compositor may contain unrelated post-processing callbacks. Only
    # explicitly requested processing participates in this export.
    for name in ("render_init", "render_pre", "render_post", "render_write", "render_complete", "render_cancel"):
        for handler in list(getattr(bpy.app.handlers, name)):
            if "dlss5" in getattr(handler, "__module__", ""):
                getattr(bpy.app.handlers, name).remove(handler)
    dlss5 = spec.get("dlss5", {}).get("enabled", False)
    engine = dnode = node = None
    evaluations = []
    if dlss5:
        # The user-installed BlenDLSS5 package supplies its runtime; no DLL is
        # bundled or downloaded by photara-forge.
        from addon_utils import enable
        package = spec.get("dlss5", {}).get("addon_module", "bl_ext.user_default.dlss5_compositor")
        if package not in bpy.context.preferences.addons:
            enable(package, default_set=False, persistent=False)
        engine = importlib.import_module(package+".engine")
        dnode = importlib.import_module(package+".node")
        dlrender = importlib.import_module(package+".render")
        dlprefs = importlib.import_module(package+".prefs")
        p = dlprefs.get_prefs()
        if p is None:
            raise ValueError("DLSS5 add-on has no registered preferences")
        p.backend, p.use_guides, p.keep_originals = "NVIDIA", True, False
        backend = engine.get_backend()
        if not backend.is_nvidia:
            raise ValueError("DLSS5 runtime unavailable; CPU preview is not DLSS5")
        dlrender.register()
        s.render.use_compositing = True
        node = dnode.find_node(s)
        if node is None or not dnode.in_path(node):
            bpy.ops.dlss5.setup()
            node = dnode.find_node(s)
        node.enabled, node.mute = True, False
        for key, value in spec["dlss5"].get("settings", {}).items():
            if key not in {"intensity", "local_structure", "local_tone", "style", "model_passes", "auto_mask"}:
                raise ValueError(f"Unsupported DLSS5 setting {key}")
            setattr(node, key, value)
        dnode.connect_guides(s, node)
        dnode.sync_all(s)
        if not dnode.guides_connected(node):
            raise ValueError("DLSS5 Depth/Motion inputs are not connected")
        original_run = engine.run

        def verified_run(color, settings, depth=None, motion=None, reset=True, stream=0):
            if depth is None or motion is None:
                raise ValueError("DLSS5 depth/motion guide capture missing")
            output = original_run(color, settings, depth=depth, motion=motion, reset=reset, stream=stream)
            if output[1] != "NVIDIA DLSS 5":
                raise ValueError("DLSS5 did not use the NVIDIA backend")
            evaluations.append(bool(reset))
            return output

        engine.run = verified_run
    else:
        s.render.use_compositing = False
    for layer in s.view_layers:
        layer.cycles.use_denoising = True
        layer.cycles.denoising_store_passes = True
        layer.cycles.denoising_store_motion_passes = True
    # Only one view layer is exported; multiple layers would produce multiple
    # temporal histories and make the expected history receipts ambiguous.
    chosen = spec.get("view_layer", s.view_layers[0].name)
    for layer in s.view_layers:
        layer.use = layer.name == chosen
    if chosen not in s.view_layers:
        raise ValueError("render.view_layer does not exist")
    settings = s.render.image_settings
    if hasattr(settings, "media_type"):
        settings.media_type = "IMAGE"
    settings.file_format, settings.color_mode, settings.color_depth = "PNG", "RGB", "8"
    settings.compression = 15
    s.render.use_file_extension = True
    count = s.frame_end-s.frame_start+1
    outputs = []
    from .io import read_json
    reference = read_json(Path(reference_dir) / "reference.json")
    selected = spec.get("cameras", list(reference["cameras"]))
    if not selected or set(selected)-reference["cameras"].keys():
        raise ValueError("render.cameras must contain calibrated camera IDs")
    for camera in selected:
        configure_camera(c, camera, reference_dir)
        s.frame_set(s.frame_start)
        if node:
            dnode.set_result_state(False, -1)
        print("VIDEO_SIM_CAMERA_BEGIN", camera, flush=True)
        with tempfile.TemporaryDirectory(prefix="photara_video_"+camera+"_") as temporary:
            s.render.filepath = str(Path(temporary) / "frame_")
            before = len(evaluations)
            bpy.ops.render.render(animation=True)
            if dlss5 and (len(evaluations)-before != count or not evaluations[before] or any(evaluations[before+1:])):
                raise ValueError("DLSS5 did not process every frame with continuous temporal history")
            frames = sorted(Path(temporary).glob("frame_*.png"))
            if len(frames) != count:
                raise ValueError("Render did not produce the complete animation")
            output = Path(directory) / (camera+".mp4")
            subprocess.run([executable, "-v", "error", "-y", "-framerate", str(c["timeline"]["fps"]),
                            "-start_number", str(s.frame_start), "-i", str(Path(temporary)/"frame_%04d.png"),
                            "-frames:v", str(count), "-vf", "scale=in_range=full:out_range=limited:out_color_matrix=bt709,setsar=1",
                            "-c:v", "libx264", "-crf", str(spec.get("crf", 17)), "-preset", "medium", "-pix_fmt", "yuv420p",
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(output)], check=True)
            metadata = json.loads(subprocess.check_output([probe, "-v", "error", "-select_streams", "v:0", "-count_frames",
                                 "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate,sample_aspect_ratio:format=duration", "-of", "json", str(output)]))
            stream = metadata["streams"][0]
            if int(stream["nb_read_frames"]) != count or stream["sample_aspect_ratio"] != "1:1":
                raise ValueError("Encoded MP4 frame count/pixel aspect is wrong")
            subprocess.run([executable, "-v", "error", "-i", str(output), "-f", "null", "-"], check=True)
            outputs.append({"camera": camera, "video": str(output), "metadata": metadata,
                            "dlss5_frames": len(evaluations)-before if dlss5 else 0})
        print("VIDEO_SIM_CAMERA_END", camera, flush=True)
    result = {"status": "passed", "videos": outputs, "samples": s.cycles.samples, "denoiser": "OPTIX",
              "temporal": True, "guides": "RGB_ALBEDO_NORMAL", "dlss5": dlss5}
    write_json(Path(directory) / "render.json", result)
    return result


def verify_temporal_log(log_path, camera_ids, frame_count):
    """Require actual native OptiX receipts; setting a checkbox is insufficient."""
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    receipts = {}
    for camera in camera_ids:
        match = re.search(r"VIDEO_SIM_CAMERA_BEGIN " + re.escape(camera) + r"\s(.*?)VIDEO_SIM_CAMERA_END " + re.escape(camera), text, re.S)
        states = re.findall(r"OptiX temporal denoising: (reset|reuse) history", match.group(1) if match else "")
        if states != ["reset"]+["reuse"]*(frame_count-1):
            raise ValueError(f"OptiX temporal receipt mismatch for {camera}: {len(states)} frames")
        receipts[camera] = {"reset": 1, "reuse": frame_count-1}
    return receipts
