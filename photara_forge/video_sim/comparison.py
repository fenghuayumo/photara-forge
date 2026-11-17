"""Reference/render inspection sheets; geometry metrics are not inferred from RGB."""
from pathlib import Path
import subprocess
import shutil
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .io import read_json, write_json


def make_comparisons(c, reference_dir, render_dir, render_result):
    reference = read_json(Path(reference_dir) / "reference.json")
    count = reference["frames"]
    sample_frames = c.get("render", {}).get("comparison_frames", sorted({1, max(1, count//2), count}))
    if any(not isinstance(f, int) or f < 1 or f > count for f in sample_frames):
        raise ValueError("comparison_frames must use 1-based Blender frames inside the timeline")
    executable = shutil.which(c.get("runtime", {}).get("ffmpeg", "ffmpeg"))
    report = []
    for video in render_result["videos"]:
        cam = video["camera"]
        spec = reference["cameras"][cam]
        mapping = reference["mappings"][cam]
        K = np.array(spec["K"])
        distortion = np.array(spec["distortion_opencv"])
        sheet = Image.new("RGB", (1280, len(sample_frames)*390), "#202020")
        draw = ImageDraw.Draw(sheet)
        records = []
        with tempfile.TemporaryDirectory(prefix="photara_compare_") as temporary:
            for row, frame in enumerate(sample_frames):
                output = Path(temporary) / f"{frame}.png"
                subprocess.run([executable, "-v", "error", "-y", "-i", video["video"], "-vf", f"select=eq(n\\,{frame-1})",
                                "-frames:v", "1", str(output)], check=True)
                path = mapping["paths"][frame-1]
                image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Cannot read reference {path}")
                undistorted = cv2.undistort(image, K, distortion)
                images = [Image.fromarray(cv2.cvtColor(undistorted, cv2.COLOR_BGR2RGB)), Image.open(output)]
                for column, im in enumerate(images):
                    im.thumbnail((630, 350))
                    sheet.paste(im, (column*640+(640-im.width)//2, row*390+35+(350-im.height)//2))
                error = mapping["time_errors_s"][frame-1]
                valid = mapping["synchronized"][frame-1]
                draw.text((8, row*390+7), f"{cam} f={frame}: undistorted reference | render   dt={error:+.4f}s   synchronized={valid}", fill="white")
                records.append({"frame": frame, "reference": path, "time_error_s": error,
                                "synchronized": valid, "quantitative_likeness": "not measured"})
        output = Path(render_dir) / (cam+"_comparison.jpg")
        sheet.save(output, quality=90)
        report.append({"camera": cam, "sheet": str(output), "samples": records})
    write_json(Path(render_dir) / "comparisons.json", report)
    return report
