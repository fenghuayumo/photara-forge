"""Render a service-scene camera with the robot and camera evaluated on the same frame.

Run inside the Photara Blender build with OptiX, native Cycles DLSS, the NVIDIA
DLSS 5 compositor extension and ffmpeg/ffprobe on PATH.
"""
import argparse
import importlib
from pathlib import Path
import subprocess
import sys
import tempfile

import addon_utils
import bpy
from mathutils import Vector
import numpy as np


SIZES = {"head": (768, 432), "wrist_left": (640, 480),
         "wrist_right": (640, 480), "overview": (704, 864)}


def configure(scene, width, height):
    # The exported RGB will go through DLSS 5 once, after the Cycles render.
    for event in ("render_init", "render_post", "render_pre", "render_complete", "render_write"):
        handlers = getattr(bpy.app.handlers, event)
        for handler in list(handlers):
            if "dlss5" in getattr(handler, "__module__", ""):
                handlers.remove(handler)

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == "OPTIX"
    if not any(device.use for device in prefs.devices):
        raise RuntimeError("An OptiX GPU is required")

    render = scene.render
    render.engine = "CYCLES"
    render.use_persistent_data = True
    render.use_compositing = render.use_sequencer = render.use_border = False
    render.use_motion_blur = False
    render.resolution_x, render.resolution_y = width, height
    render.resolution_percentage = 100
    render.pixel_aspect_x = render.pixel_aspect_y = 1
    cycles = scene.cycles
    cycles.device = "GPU"
    cycles.samples = 6
    cycles.use_denoising = cycles.use_animated_seed = True
    cycles.denoiser = "DLSS"
    cycles.denoising_upscale_quality = "NONE"
    cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    for index, layer in enumerate(scene.view_layers):
        layer.use = index == 0
        for prop in layer.bl_rna.properties:
            if prop.identifier.startswith("use_pass_") and prop.identifier != "use_pass_combined" and not prop.is_readonly:
                setattr(layer, prop.identifier, False)
        layer.cycles.denoising_store_passes = False
        if hasattr(layer.cycles, "denoising_store_motion_passes"):
            layer.cycles.denoising_store_motion_passes = False
    settings = render.image_settings
    settings.media_type = "IMAGE"
    settings.file_format = "PNG"
    settings.color_mode = "RGB"
    settings.color_depth = "8"
    settings.compression = 5


def bake_overview(scene, width, height):
    source = scene.objects["RobotPick_Overview"]
    camera = source.copy()
    scene.collection.objects.link(camera)
    camera.animation_data_clear()
    camera.constraints.clear()
    camera.parent = None
    camera.rotation_mode = "XYZ"
    scene.camera = camera
    table = np.array(scene.objects["求解毛巾 | 连续织物"].matrix_world)
    links = [scene.objects["G1::" + name] for name in (
        "pelvis", "head_link", "right_ankle_roll_link", "left_ankle_roll_link",
        "left_dex1_base_link", "right_dex1_base_link")]
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        matrix = source.matrix_world.normalized().copy()
        proj = source.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=width, y=height)
        points = np.array([obj.matrix_world.translation[:] for obj in links])
        points = np.vstack([points, points[1] + [0, 0, .18],
                            table[:3, 3], (table @ [1.23, .6, 0, 1])[:3]])
        center = (points.min(0) + points.max(0)) / 2
        axes = np.array(matrix.to_3x3())
        local = (points - center) @ axes
        margin = np.maximum(abs(local[:, 0]) * proj[0][0], abs(local[:, 1]) * proj[1][1]) / .85
        matrix.translation = Vector(center + axes[:, 2] * max(local[:, 2] + margin))
        camera.matrix_world = matrix
        camera.keyframe_insert("location", frame=frame)
        camera.keyframe_insert("rotation_euler", frame=frame)


def encode(directory, first, count, width, height, fps):
    package = "bl_ext.user_default.dlss5_compositor"
    if package not in bpy.context.preferences.addons:
        addon_utils.enable(package, default_set=False)
    importlib.import_module(package + ".prefs").get_prefs().backend = "NVIDIA"
    backend = importlib.import_module(package + ".engine").get_backend()
    if not backend.is_nvidia:
        raise RuntimeError("NVIDIA DLSS 5 backend unavailable")
    output = directory / "encoded.mp4"
    decoder = subprocess.Popen(["ffmpeg", "-v", "error", "-start_number", str(first),
        "-i", str(directory / "f%04d.png"), "-frames:v", str(count), "-f", "rawvideo",
        "-pix_fmt", "rgba", "-"], stdout=subprocess.PIPE)
    try:
        with subprocess.Popen(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(output)], stdin=subprocess.PIPE) as encoder:
            for frame in range(first, first + count):
                raw = decoder.stdout.read(width * height * 4)
                if len(raw) != width * height * 4:
                    raise RuntimeError(f"Incomplete source frame {frame}")
                image = np.frombuffer(raw, np.uint8).reshape(height, width, 4)
                enhanced = backend.process(image, dict(intensity=.5, structure=.5, tone=.5,
                                                      style=0, passes=1), reset=True)
                encoder.stdin.write(enhanced.tobytes())
            encoder.stdin.close()
            if encoder.wait() or decoder.wait():
                raise RuntimeError("FFmpeg export failed")
    finally:
        decoder.stdout.close()
        if decoder.poll() is None:
            decoder.kill()
        decoder.wait()
    decoded = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames",
        "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(output)])
    if int(decoded) != count:
        raise RuntimeError("Encoded frame count differs from requested interval")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", choices=SIZES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=3944)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    scene = bpy.context.scene
    if not scene.frame_start <= args.first <= args.last <= scene.frame_end:
        parser.error("Requested range is outside the scene timeline")
    width, height = SIZES[args.view]
    configure(scene, width, height)
    scene.frame_start, scene.frame_end, scene.frame_step = args.first, args.last, 1
    if args.view == "overview":
        bake_overview(scene, width, height)
    else:
        scene.camera = scene.objects["Robot_cam_" + args.view]
    scene.frame_set(args.first)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        directory = Path(tmp)
        scene.render.filepath = str(directory.resolve() / "f")
        bpy.ops.render.render(animation=True)
        fps = scene.render.fps / scene.render.fps_base
        encoded = encode(directory, args.first, args.last - args.first + 1, width, height, fps)
        encoded.replace(args.output)


if __name__ == "__main__":
    main()
