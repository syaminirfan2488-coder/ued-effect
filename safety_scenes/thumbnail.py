"""YouTube thumbnail (1280x720) for the UiTM PERLIS SAFETY ALERT safety segment.

Left: the smoking freeze-frame (clip A @ 3.15 s) with a no-smoking sign over the cigarette.
Right: the electrical freeze-frame (clip C @ 4.10 s, hand below the box, no contact) with the
electrical hazard sign. Big title across the bottom.
Usage: python3 thumbnail.py out.png
"""
import io
import os
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scenes  # noqa: E402
from scenes import (F_BLACK, F_MONO, RED, WHITE, brackets, grade, iso_electric,  # noqa: E402
                    prohibition, text_block, text_rgba)

TW, TH = 1280, 720
SPLIT = 640


def over(base, rgba, cx, cy, opacity=1.0, anchor="c"):
    """Alpha-composite onto a canvas of any size (the video helper assumes 1080x1920)."""
    h, w = rgba.shape[:2]
    x0 = int(round(cx - w / 2)) if anchor == "c" else int(round(cx))
    y0 = int(round(cy - h / 2))
    bx0, by0 = max(x0, 0), max(y0, 0)
    bx1, by1 = min(x0 + w, base.shape[1]), min(y0 + h, base.shape[0])
    if bx0 >= bx1 or by0 >= by1:
        return
    src = rgba[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0]
    a = src[..., 3:4] * opacity
    base[by0:by1, bx0:bx1] = base[by0:by1, bx0:bx1] * (1 - a) + src[..., :3] * a


def frame(clip, t):
    path = os.path.join(HERE, "footage", clip)
    png = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", path, "-frames:v", "1",
                          "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    return Image.open(io.BytesIO(png)).convert("RGB")


def panel(img, box, size):
    im = img.resize(size, Image.LANCZOS, box=box)
    return np.asarray(im, np.float32) / 255.0


def main(out):
    # left: smoking, region x 270-1070, y 560-1460 -> 640x720 (scale 0.8)
    left = panel(frame("A_smoking.mp4", 3.15), (270, 560, 1070, 1460), (SPLIT + 120, TH))
    left = grade(left, 0.35)
    # right: electrical box + wet hand, region x 0-480, y 700-1240 -> 640x720 (scale 4/3)
    right = panel(frame("C_electrical_box.mp4", 4.10), (0, 700, 480, 1240), (SPLIT, TH))
    right = grade(right, 0.55)

    canvas = np.zeros((TH, TW, 3), np.float32)
    canvas[:, :SPLIT + 120] = left
    yy, xx = np.mgrid[0:TH, 0:TW].astype(np.float32)
    edge = SPLIT + 70 - (yy - TH / 2) * 0.18          # slanted split line
    mask = xx >= edge
    rpad = np.zeros((TH, TW, 3), np.float32)
    rpad[:, SPLIT:] = right
    canvas[mask] = rpad[mask]
    stripe = np.abs(xx - edge) < 7
    canvas[stripe] = RED * 1.1

    # red warning light at the edges, darker bottom for the title
    ex = np.clip(((xx - TW / 2) / (TW / 2)) ** 2 + ((yy - TH / 2) / (TH / 2)) ** 2, 0, 1.5) ** 1.6
    canvas += ex[..., None] * RED * 0.35
    canvas *= 1 - (np.clip((yy - 360) / 300, 0, 1) ** 1.3)[..., None] * 0.82

    # graphics on the footage
    over(canvas, prohibition(210), 540, 392, 1.0)
    brackets(canvas, SPLIT + 145, 115, SPLIT + 415, 385, RED * 1.15, 6, 40)
    over(canvas, iso_electric(170), TW - 110, 112, 1.0)

    # title
    tag_txt = text_rgba("UiTM PERLIS", F_BLACK, 52, WHITE, 2)
    box = np.zeros((tag_txt.shape[0] + 26, tag_txt.shape[1] + 44, 4), np.float32)
    box[..., :3] = RED
    box[..., 3] = 1
    over(canvas, box, 40, 62, 1.0, anchor="l")
    over(canvas, tag_txt, 62, 62, 1.0, anchor="l")
    title = text_block("SAFETY ALERT!", F_BLACK, 170, 1160, WHITE, True)
    shadow = title.copy()
    shadow[..., :3] = 0
    over(canvas, shadow, TW / 2 + 6, 572 + 6, 0.8)
    over(canvas, title, TW / 2, 572, 1.0)
    sub = text_rgba("NO SMOKING  •  NO WET HANDS NEAR ELECTRICITY", F_MONO, 30, WHITE, 3)
    bar = np.zeros((sub.shape[0] + 22, sub.shape[1] + 50, 4), np.float32)
    bar[..., :3] = RED
    bar[..., 3] = 0.95
    over(canvas, bar, TW / 2, 676, 1.0)
    over(canvas, sub, TW / 2, 676, 1.0)

    Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8)).save(out, optimize=True)
    print("wrote", out, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "thumbnail.png")
