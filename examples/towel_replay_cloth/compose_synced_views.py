"""Compose a frame-inclusive excerpt from the 1920x1080 service comparison layout.

The template contains the three recordings and frame labels. All five inputs
start at scene frame 1 and are constant-rate 30 fps.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile


PANELS = {
    "head": (600, 40, 560, 315),
    "wrist_left": (670, 400, 420, 315),
    "wrist_right": (670, 760, 420, 315),
    "overview": (1192, 78, 704, 864),
}


def probe(path, decode=False):
    options = ["-count_frames"] if decode else []
    raw = subprocess.check_output(["ffprobe", "-v", "error", *options, "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,nb_read_frames",
        "-of", "json", str(path)])
    return json.loads(raw)["streams"][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("camera_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=3944)
    args = parser.parse_args()
    if not 1 <= args.first <= args.last:
        parser.error("Invalid scene frame interval")
    inputs = [args.template, *(args.camera_directory / f"robot_pick_dlss5_{name}.mp4" for name in PANELS)]
    cmd = ["ffmpeg", "-v", "error", "-xerror"]
    filters = []
    for i, path in enumerate(inputs):
        info = probe(path)
        if Fraction(info["r_frame_rate"]) != 30 or int(info["nb_frames"]) < args.last:
            parser.error(f"Expected 30 fps and coverage through frame {args.last} in {path}")
        if i == 0 and (info["width"], info["height"]) != (1920, 1080):
            parser.error("Expected the 1920x1080 seven-view template")
        cmd.extend(["-threads", "2", "-i", str(path)])
        filters.append(f"[{i}:v]trim=start_frame={args.first-1}:end_frame={args.last},setpts=PTS-STARTPTS[c{i}]")
    base = "c0"
    for i, (x, y, width, height) in enumerate(PANELS.values(), 1):
        filters.append(f"[c{i}]scale={width}:{height},setsar=1[p{i}]")
        filters.append(f"[{base}][p{i}]overlay={x}:{y}:shortest=1[m{i}]")
        base = f"m{i}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        result = Path(tmp) / "comparison.mp4"
        subprocess.run([*cmd, "-filter_complex_threads", "4", "-filter_complex", ";".join(filters),
                        "-map", f"[{base}]", "-an", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(result)], check=True)
        if int(probe(result, decode=True)["nb_read_frames"]) != args.last - args.first + 1:
            raise RuntimeError("Decoded video length differs from the requested range")
        result.replace(args.output)


if __name__ == "__main__":
    main()
