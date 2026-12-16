"""UiTM PERLIS SAFETY ALERT - mid-presentation safety segment (9:16, 1080x1920, 30 fps, 75.35 s).

Your clips play in full (35.35 s; contact moments removed) plus 40 s of added freezes / slow motion / warnings / outro;
see timeline.py for the edit.

Built from the four phone clips in footage/:
  A_smoking.mp4        person with a cigarette (prop) outside a campus building
  B_wet_hands.mp4      person washing hands at an outdoor tap
  C_electrical_box.mp4 person reaching towards a wall-mounted distribution box, then stepping back
  D_drying_hands.mp4   person drying hands with paper towel, thumbs-up

The source clips are 60 fps; slow-motion uses the in-between frames. Frames are first decoded
to JPEG (see FRAMES below) by:  ffmpeg -i footage/A_smoking.mp4 -q:v 2 -start_number 0 FRAMES/A/%04d.jpg

Usage: python3 scenes.py FRAMES_DIR audio.wav out.mp4 [--preview f1,f2,...]

The electrical clip is never shown between 4.10 s and 6.00 s of the source, which is where the
hand is at the box; the freeze frame (4.10 s) is taken before that.
"""
import math
import os
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "safety_intro"))
from render import (F_BLACK, F_BOLD, F_MONO, F_SEMI, RED, RED_RGB, WHITE, add_light,  # noqa: E402
                    clamp01, ease_io, ease_out, font, glow_of, grain, over, text_rgba)

W, H, FPS = 1080, 1920, 30
from timeline import SEGS, T, TOTAL  # noqa: E402

DUR = TOTAL
NF = int(math.ceil(DUR * FPS - 1e-6))      # 2261 frames (75.35 s rounded up to a whole frame)
SRC_FPS = 60
SRC_W, SRC_H = 1072, 1920
S0 = max(W / SRC_W, H / SRC_H)
NFRAMES = {"A": 484, "B": 576, "C": 516, "D": 704}
GREEN = np.array([0.18, 0.78, 0.45], np.float32)
GREEN_RGB = (46, 199, 115)
FRAMES = None

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
VIGNETTE = 1 - 0.55 * np.clip(((XX - W / 2) / (W * 0.8)) ** 2 + ((YY - H / 2) / (H * 0.65)) ** 2, 0, 1)
EDGE = np.clip(((XX - W / 2) / (W * 0.5)) ** 2 + ((YY - H / 2) / (H * 0.5)) ** 2, 0, 1.5) ** 1.5
BOTTOM = np.clip((YY - 1020) / 600, 0, 1) ** 1.2          # lower-third darkening for text
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

# points of interest in source coordinates (used to place graphics on the footage)
CIGARETTE = (862, 1058)            # clip A @ 3.15 s
BOX_C_FREEZE = (118, 800, 302, 972)  # clip C @ 4.10 s, distribution box
HAND_C_FREEZE = (230, 985, 365, 1105)
BOX_C_LATE = (344, 860, 524, 1032)   # clip C @ ~8.1 s


def seg_at(t):
    for i, s in enumerate(SEGS):
        if s["t0"] <= t < s["t1"]:
            return i
    return len(SEGS) - 1


@lru_cache(maxsize=48)
def src_frame(clip, idx):
    idx = int(min(max(idx, 0), NFRAMES[clip] - 1))
    return Image.open(os.path.join(FRAMES, clip, "%04d.jpg" % idx)).convert("RGB")


def cam_at(seg, t):
    p = clamp01((t - seg["t0"]) / (seg["t1"] - seg["t0"]))
    e = p ** 2 * (3 - 2 * p) if seg.get("ease") != "in" else p ** 1.8
    c0, c1 = seg["c0"], seg["c1"]
    return tuple(a + (b - a) * e for a, b in zip(c0, c1))


def cam_box(cx, cy, z):
    s = S0 * z
    rw, rh = W / s, H / s
    x0 = min(max(cx - rw / 2, 0), SRC_W - rw)
    y0 = min(max(cy - rh / 2, 0), SRC_H - rh)
    return x0, y0, s


def to_screen(pt, cam):
    x0, y0, s = cam_box(*cam)
    return (pt[0] - x0) * s, (pt[1] - y0) * s


def footage(seg, t):
    """Graded footage for segment at output time t (t may run past t1 for transitions)."""
    if seg["clip"] == "END":
        return end_bg()
    if seg["s1"] is None:
        st = seg["s0"]
    else:
        st = seg["s0"] + (t - seg["t0"]) * (seg["s1"] - seg["s0"]) / (seg["t1"] - seg["t0"])
    img = src_frame(seg["clip"], round(st * SRC_FPS))
    cam = cam_at(seg, t)
    x0, y0, s = cam_box(*cam)
    out = img.resize((W, H), Image.BICUBIC, box=(x0, y0, x0 + W / s, y0 + H / s))
    return np.asarray(out, np.float32) / 255.0


@lru_cache(maxsize=1)
def end_bg():
    img = src_frame("D", round(11.55 * SRC_FPS)).resize((W, H), Image.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(40))
    a = np.asarray(img, np.float32) / 255.0
    lum = a @ LUMA
    a = lum[..., None] * 0.6 + a * 0.4
    return a * 0.16


def grade(x, danger=0.0, calm=0.0):
    """One consistent cinematic grade for all footage, plus danger (red) / calm variants."""
    lum = x @ LUMA
    x = lum[..., None] + (x - lum[..., None]) * 0.86            # slightly muted saturation
    x = 0.5 + (x - 0.5) * 1.10                                  # contrast
    x += (1 - lum)[..., None] * np.array([-0.012, 0.006, 0.022], np.float32)   # teal shadows
    x += lum[..., None] * np.array([0.025, 0.008, -0.022], np.float32)          # warm highlights
    x *= 0.93
    if danger > 0:
        lum2 = x @ LUMA
        x = x * (1 - 0.75 * danger) + lum2[..., None] * 0.75 * danger
        x = 0.5 + (x - 0.5) * (1 + 0.25 * danger)
        x *= 1 - 0.38 * danger
        x *= np.array([1.0, 1 - 0.30 * danger, 1 - 0.30 * danger], np.float32)
    if calm > 0:
        x = x * (1 - 0.10 * calm) + (lum[..., None] * np.array([0.92, 1.0, 1.04], np.float32)) * 0.10 * calm
    return x


def motion_blur_h(img, n):
    if n < 2:
        return img
    c = np.cumsum(np.pad(img, ((0, 0), (n, 0), (0, 0)), mode="edge"), axis=1)
    return (c[:, n:] - c[:, :-n]) / n


def zoom_img(img, z):
    if abs(z - 1) < 1e-3:
        return img
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    rw, rh = W / z, H / z
    im = im.resize((W, H), Image.BILINEAR, box=((W - rw) / 2, (H - rh) / 2, (W + rw) / 2, (H + rh) / 2))
    return np.asarray(im, np.float32) / 255.0


# ------------------------------------------------------------------ graphics
@lru_cache(maxsize=None)
def text_block(text, path, size, maxw, color=WHITE, fit=False, gap=1.18, align="c"):
    if fit:
        while font(path, size).getlength(text) > maxw and size > 20:
            size -= 2
    f = font(path, size)
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        trial = (cur + " " + w_).strip()
        if f.getlength(trial) <= maxw or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w_
    lines.append(cur)
    asc, desc = f.getmetrics()
    lh = int(size * gap)
    wmax = int(max(f.getlength(l) for l in lines)) + 8
    im = Image.new("RGBA", (wmax, lh * (len(lines) - 1) + asc + desc + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i, l in enumerate(lines):
        lw = f.getlength(l)
        x = (wmax - lw) / 2 if align == "c" else 4
        d.text((x, 4 + i * lh), l, font=f, fill=color)
    bb = im.getbbox()
    im = im.crop((0, max(bb[1] - 4, 0), wmax, bb[3] + 4))
    return np.asarray(im, np.float32) / 255.0


@lru_cache(maxsize=None)
def glow_cached(key, radius, color):
    return glow_of(text_block(*key), radius, color)


def anim(t, t_in, t_out=None, dur=0.28, out_dur=0.25):
    a = ease_out((t - t_in) / dur)
    if t_out is not None:
        a *= 1 - ease_io((t - t_out) / out_dur)
    return a


def stack(top, keys, gaps):
    """Centre y of each text block stacked downward from `top` with the given gaps."""
    ys, y = [], top
    for i, k in enumerate(keys):
        h = text_block(*K[k]).shape[0]
        ys.append(y + h / 2)
        y += h + (gaps[i] if i < len(gaps) else 0)
    return ys


def put_text(base, t, key, cy, t_in, t_out=None, punch=False, glow=None, cx=W / 2, banner=False):
    a = anim(t, t_in, t_out)
    if a <= 0.001:
        return
    layer = text_block(*key)
    if punch:
        sc = 1 + 0.32 * math.exp(-max(t - t_in, 0) * 11)
        dy = 0
    else:
        sc = 1.0
        dy = (1 - ease_out((t - t_in) / 0.4)) * 36
    if banner:
        over(base, banner_box(layer.shape[0], layer.shape[1]), cx, cy + dy, a, sc)
    if glow is not None:
        over(base, glowed(key, tuple(float(v) for v in glow)), cx, cy + dy, a * 0.85, sc)
    over(base, layer, cx, cy + dy, a, sc)


@lru_cache(maxsize=None)
def banner_box(h, w):
    b = np.zeros((h + 44, w + 80, 4), np.float32)
    b[..., :3] = RED
    b[..., 3] = 0.96
    return b


@lru_cache(maxsize=None)
def glowed(key, color):
    return glow_of(text_block(*key), 26, np.asarray(color, np.float32))


@lru_cache(maxsize=None)
def prohibition(size, with_cigarette=False):
    S = size * 2
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lw = int(S * 0.105)
    m = int(S * 0.04)
    if with_cigarette:
        d.ellipse([m, m, S - m, S - m], fill=(255, 255, 255, 235))
        cy = S * 0.55
        d.rectangle([S * 0.2, cy - S * 0.045, S * 0.66, cy + S * 0.045], fill=(25, 25, 28, 255))
        d.rectangle([S * 0.66, cy - S * 0.045, S * 0.80, cy + S * 0.045], fill=(25, 25, 28, 255))
        d.rectangle([S * 0.645, cy - S * 0.045, S * 0.665, cy + S * 0.045], fill=(255, 255, 255, 255))
        for k in range(3):
            x = S * (0.70 + k * 0.05)
            d.arc([x - S * 0.03, cy - S * 0.30, x + S * 0.03, cy - S * 0.09], 90, 270, fill=(25, 25, 28, 255), width=int(S * 0.02))
    # white outline for contrast, then red ring + slash
    d.ellipse([m - 6, m - 6, S - m + 6, S - m + 6], outline=(255, 255, 255, 200), width=6)
    d.ellipse([m, m, S - m, S - m], outline=RED_RGB + (255,), width=lw)
    r = S / 2 - m - lw / 2
    c = S / 2
    a = math.radians(45)
    d.line([(c - r * math.cos(a), c - r * math.sin(a)), (c + r * math.cos(a), c + r * math.sin(a))],
           fill=RED_RGB + (255,), width=lw)
    im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


@lru_cache(maxsize=None)
def iso_electric(size):
    """ISO 7010 W012-style electrical hazard sign: yellow triangle, black border and bolt."""
    S = size * 2
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    p = S * 0.05
    tri = [(S / 2, p), (p, S - p * 2.2), (S - p, S - p * 2.2)]
    d.polygon(tri, fill=(20, 20, 20, 255))
    cx, cy = S / 2, (tri[0][1] + 2 * tri[1][1]) / 3
    k = 0.80
    inner = [(cx + (x - cx) * k, cy + (y - cy) * k) for x, y in tri]
    d.polygon(inner, fill=(255, 205, 0, 255))
    u = S * 0.07
    pts = [(0.45, -3.0), (-1.4, 0.5), (-0.05, 0.5), (-0.75, 3.0), (1.45, -0.7), (0.1, -0.7), (0.95, -3.0)]
    d.polygon([(cx + x * u, cy + 0.25 * u + y * u) for x, y in pts], fill=(20, 20, 20, 255))
    im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


@lru_cache(maxsize=None)
def shield(size, color=GREEN_RGB):
    S = size * 2
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pts = []
    for i in range(41):
        a = i / 40
        x = S * (0.12 + 0.76 * a)
        top = S * (0.10 + 0.05 * math.sin(a * math.pi))
        pts.append((x, top))
    for i in range(41):
        a = 1 - i / 40
        x = S * (0.12 + 0.76 * a)
        y = S * 0.45 + S * 0.47 * math.sin(math.pi * (0.5 - abs(a - 0.5))) ** 0.9
        pts.append((x, y))
    d.polygon(pts, fill=color + (255,))
    d.line([(S * 0.31, S * 0.50), (S * 0.45, S * 0.64), (S * 0.71, S * 0.36)], fill=(255, 255, 255, 255),
           width=int(S * 0.075), joint="curve")
    im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


def brackets(base, x0, y0, x1, y1, col, th=5, ln=46, alpha=1.0):
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    col = np.asarray(col, np.float32)
    for (x, y, sx, sy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        xa, xb = sorted([x, x + sx * ln])
        ya, yb = sorted([y, y + sy * ln])
        for sl in [(slice(max(y - th // 2, 0), max(y + th - th // 2, 0)), slice(max(xa, 0), max(xb, 0))),
                   (slice(max(ya, 0), max(yb, 0)), slice(max(x - th // 2, 0), max(x + th - th // 2, 0)))]:
            base[sl] = base[sl] * (1 - alpha) + col * alpha


def tag(base, text, cx, cy, a, bg=RED, fg=WHITE, size=34, path=F_MONO, track=4):
    if a <= 0.001:
        return
    tx = text_rgba(text, path, size, fg, track)
    box = np.zeros((tx.shape[0] + 26, tx.shape[1] + 44, 4), np.float32)
    box[..., :3] = bg
    box[..., 3] = 0.92
    over(base, box, cx, cy, a)
    over(base, tx, cx, cy, a)


def pulses(t, times, tau=0.12):
    return sum(math.exp(-(t - p) / tau) for p in times if t >= p)


# ------------------------------------------------------------------ text keys (exact wording)
K = dict(
    nosmoke=("NO SMOKING!", F_BLACK, 170, 860, WHITE, True),
    prohibited=("Smoking is prohibited.", F_BOLD, 66, 960, WHITE),
    protect=("Protect yourself and others.", F_BOLD, 66, 960, WHITE),
    danger=("DANGER!", F_BLACK, 190, 860, WHITE, True),
    elec=("ELECTRICAL HAZARD!", F_BLACK, 110, 940, WHITE, True),
    never=("NEVER TOUCH AN ELECTRICAL DISTRIBUTION BOX WITH WET HANDS.", F_BLACK, 58, 900, WHITE),
    shock=("RISK OF ELECTRIC SHOCK", F_MONO, 36, 900, WHITE),
    dry=("KEEP YOUR HANDS DRY!", F_BLACK, 120, 940, WHITE, True),
    ensure=("ALWAYS ENSURE YOUR HANDS ARE COMPLETELY DRY.", F_BLACK, 56, 880, WHITE),
    reminder=("Only authorised and qualified personnel should operate electrical distribution equipment.",
              F_BOLD, 56, 860, WHITE),
    m1=("NO SMOKING.", F_BLACK, 160, 920, WHITE, True),
    m2=("NO WET HANDS NEAR ELECTRICAL EQUIPMENT.", F_BLACK, 96, 920, WHITE),
    m3=("SAFETY FIRST. ALWAYS.", F_BLACK, 124, 940, WHITE),
    f1=("YOUR SAFETY IS YOUR RESPONSIBILITY.", F_BLACK, 84, 940, WHITE),
    f2=("STAY ALERT. STAY SAFE.", F_BLACK, 92, 820, WHITE, True),
)


# ------------------------------------------------------------------ per-scene overlays
def seg(name):
    return next(x for x in SEGS if x["name"] == name)


def overlay_scene1(base, t):
    f0 = T["s1f"]
    out_t = T["s2box"] - 0.25
    # prohibition over the frozen cigarette
    if f0 <= t < T["s1c"] + 0.1:
        cx, cy = to_screen(CIGARETTE, cam_at(seg("s1f"), min(t, T["s1c"])))
        p = t - (f0 + 0.08)
        if p > 0:
            sc = 1.0 + 0.6 * math.exp(-p * 9) * math.cos(p * 18)
            a = clamp01(p / 0.08) * (1 - clamp01((t - T["s1c"] + 0.1) / 0.15))
            over(base, prohibition(440), cx, cy, a, sc)
    # small pictogram once the footage runs again
    a_icon = anim(t, T["s1c"] + 0.05, out_t)
    over(base, prohibition(200, True), W / 2, 1110, a_icon, 1 + 0.2 * math.exp(-max(t - T["s1c"], 0) * 8))
    y = stack(1250, ["nosmoke", "prohibited", "protect"], [58, 18])
    put_text(base, t, K["nosmoke"], y[0], f0 + 0.25, out_t, punch=True, banner=True)
    put_text(base, t, K["prohibited"], y[1], f0 + 1.9, out_t)
    put_text(base, t, K["protect"], y[2], f0 + 3.4, out_t)


def overlay_scene2(base, t):
    sb = seg("s2box")
    if sb["t0"] + 0.1 <= t < sb["t1"]:
        cam = cam_at(sb, t)
        x0, y0 = to_screen(BOX_C_LATE[:2], cam)
        x1, y1 = to_screen(BOX_C_LATE[2:], cam)
        k = ease_out((t - sb["t0"] - 0.2) / 0.35)
        pad = 40 + 60 * (1 - k)
        brackets(base, x0 - pad, y0 - pad, x1 + pad, y1 + pad, RED * 1.1, 6, 60, k)
        tag(base, "ELECTRICAL DISTRIBUTION BOX", W / 2, min(y1 + pad + 80, 1560),
            anim(t, sb["t0"] + 0.4, sb["t1"] - 0.15), size=30)
    if T["s2b2"] <= t < T["s2b3"] + 1.5:
        tag(base, "WET HANDS", W / 2, 1560, anim(t, T["s2b2"] + 0.4, T["s2b3"] + 1.2),
            bg=np.array([0.05, 0.05, 0.06], np.float32), size=34)
    sf = seg("s2f")
    f0, f1 = sf["t0"], sf["t1"]
    if f0 <= t < f1 + 0.2:
        cam = cam_at(sf, min(t, f1))
        bx0, by0 = to_screen(BOX_C_FREEZE[:2], cam)
        bx1, by1 = to_screen(BOX_C_FREEZE[2:], cam)
        hx0, hy0 = to_screen(HAND_C_FREEZE[:2], cam)
        hx1, hy1 = to_screen(HAND_C_FREEZE[2:], cam)
        out = 1 - ease_io((t - f1 + 0.25) / 0.25)
        blink = 1.0 if (int((t - f0) * 4) % 2 == 0 or t > f0 + 1.5) else 0.35
        k = ease_out((t - f0 - 0.1) / 0.3)
        brackets(base, bx0 - 24, by0 - 24, bx1 + 24, by1 + 24, RED * 1.15, 7, 54, k * blink * out)
        brackets(base, hx0 - 18, hy0 - 18, hx1 + 18, hy1 + 18, np.array([1, 1, 1], np.float32), 4, 36, k * 0.8 * out)
        if t >= f0 + 0.5:   # gap marker: the hand has not touched the box
            gx = int((max(bx0, hx0) + min(bx1, hx1)) / 2)
            ga, gb = int(by1 + 6), int(hy0 - 6)
            for yy in range(ga, gb, 18):
                sl = (slice(yy, min(yy + 9, gb)), slice(gx - 3, gx + 3))
                base[sl] = RED * 1.2 * out + base[sl] * (1 - out)
        icon_p = t - f0 - 0.12
        if icon_p > 0:
            over(base, iso_electric(300), W / 2, 330, clamp01(icon_p / 0.06) * out,
                 1 + 0.5 * math.exp(-icon_p * 9) * math.cos(icon_p * 16))
        sh = anim(t, f0 + 4.0, f1 - 0.25)
        if sh > 0:
            fl = 1.0 if (t > f0 + 4.8 or int((t - f0 - 4.0) * 6) % 2 == 0) else 0.25
            tag(base, "RISK OF ELECTRIC SHOCK", W / 2, 530, sh * fl, size=36)
        y = stack(1300, ["danger", "elec", "never"], [40, 36])
        put_text(base, t, K["danger"], y[0], f0 + 0.25, f1 - 0.25, punch=True, banner=True)
        put_text(base, t, K["elec"], y[1], f0 + 0.65, f1 - 0.25, punch=True)
        put_text(base, t, K["never"], y[2], f0 + 2.0, f1 - 0.25)


def overlay_scene3(base, t):
    b0 = T["s3b"]
    t_off = b0 + 6.0
    y = stack(1300, ["dry", "ensure"], [56])
    put_text(base, t, K["dry"], y[0], b0 + 0.4, t_off, punch=True, glow=GREEN * 0.9)
    k = ease_out((t - b0 - 0.55) / 0.4) * (1 - ease_io((t - t_off) / 0.25))
    if k > 0:
        w = int(520 * k)
        yl = int((y[0] + y[1]) / 2)
        base[yl - 3:yl + 3, W // 2 - w // 2:W // 2 + w // 2] = GREEN
    put_text(base, t, K["ensure"], y[1], b0 + 1.6, t_off)
    r0, r1 = b0 + 6.4, T["s3c"] + 3.6
    a = anim(t, r0, r1, 0.35)
    if a > 0:
        panel = np.clip((YY[1000:1800] - 1000) / 120, 0, 1)[..., None] * 0.55 * a
        base[1000:1800] *= 1 - panel
        over(base, shield(150), W / 2, 1120, a, 1 + 0.3 * math.exp(-max(t - r0, 0) * 9))
        tag(base, "SAFETY REMINDER", W / 2, 1250, a, bg=GREEN * 0.85, size=32)
        put_text(base, t, K["reminder"], 1440, r0 + 0.25, r1)


def overlay_scene4(base, t):
    cards = [("s4m1", "m1", "smoke"), ("s4m2", "m2", "elec"), ("s4m3", "m3", "ok")]
    for (name, key, icon) in cards:
        sg = seg(name)
        a0, a1 = sg["t0"], sg["t1"]
        if a0 - 0.05 <= t < a1 + 0.05:
            a = anim(t, a0 + 0.08, a1 - 0.2, 0.25, 0.18)
            ic = {"smoke": lambda: prohibition(230, True), "elec": lambda: iso_electric(250),
                  "ok": lambda: shield(220)}[icon]()
            over(base, ic, W / 2, 700, a, 1 + 0.35 * math.exp(-max(t - a0, 0) * 10))
            put_text(base, t, K[key], 960, a0 + 0.12, a1 - 0.2, punch=True)
    e0 = T["s4end"]
    if t >= e0 + 0.2:
        y = stack(780, ["f1", "f2"], [110])
        put_text(base, t, K["f1"], y[0], e0 + 0.2)
        k = ease_out((t - e0 - 0.5) / 0.5)
        w = int(560 * k)
        yl = int((y[0] + y[1]) / 2) + 4
        base[yl - 3:yl + 3, W // 2 - w // 2:W // 2 + w // 2] = RED
        put_text(base, t, K["f2"], y[1], e0 + 0.8, banner=True)


# ------------------------------------------------------------------ frame
def ramp(t, a, b):
    return clamp01((t - a) / (b - a))


def danger_amt(t):
    if t < T["s1f"]:
        return 0.0
    if t < T["s1c"]:
        return 0.7
    if t < T["s2box"]:
        return 0.22 + 0.08 * math.sin((t - T["s1c"]) * 2 * math.pi)
    if t < T["s2c2"]:
        return 0.12 if t < T["s2b1"] else 0.06
    if t < T["s2f"]:
        return 0.12 + 0.3 * ramp(t, T["s2c2"], T["s2f"])
    if t < T["s3a"]:
        return 0.8
    if t < T["s3a"] + 1.0:
        return 0.8 * (1 - ease_io(t - T["s3a"]))
    if T["s4m2"] <= t < T["s4m3"]:
        return 0.35
    return 0.0


def calm_amt(t):
    if T["s3a"] <= t < T["s4m1"]:
        return ease_io((t - T["s3a"]) / 1.5)
    if T["s4m3"] <= t < T["s4end"]:
        return 1.0
    return 0.0


FLASH_RED = [T["s1f"], T["s1f"] + 0.5, T["s1f"] + 1.0, T["s2f"], T["s2f"] + 0.4, T["s2f"] + 0.8]
FLASH_WHITE = [T["s1f"], T["s2f"], T["s3a"], T["s4m2"], T["s4m3"]]


def compose(t):
    i = seg_at(t)
    sg = SEGS[i]
    img = footage(sg, t)
    lt = t - sg["t0"]
    trd = sg.get("trd", 0) / FPS
    if i > 0 and lt < trd:
        prev = SEGS[i - 1]
        pimg = footage(prev, t)
        p = lt / trd
        kind = sg.get("tr")
        if kind == "whip":
            blur = int(80 * math.sin(p * math.pi)) + 1
            a = np.roll(motion_blur_h(pimg, blur), -int(W * 0.35 * p), axis=1)
            b = np.roll(motion_blur_h(img, blur), int(W * 0.35 * (1 - p)), axis=1)
            m = ease_io(p)
            img = a * (1 - m) + b * m
        elif kind == "zoom":
            m = ease_io(p)
            img = zoom_img(pimg, 1 + 0.25 * m) * (1 - m) + zoom_img(img, 1.25 - 0.25 * m) * m
        else:
            m = ease_io(p)
            img = pimg * (1 - m) + img * m
    if sg["clip"] != "END":
        img = grade(img, danger_amt(t), calm_amt(t))
    base = img
    text_on = (T["s1f"] + 0.1 <= t < T["s2box"]) or (T["s2f"] + 0.1 <= t < T["s3a"] + 0.1) \
        or (T["s3b"] + 0.3 <= t < T["s3c"] + 3.9)
    if text_on:
        base *= 1 - BOTTOM[..., None] * 0.72
    if T["s2f"] + 0.1 <= t < T["s3a"] + 0.1:
        top = np.clip((620 - YY[:700]) / 620, 0, 1)[..., None] * 0.6
        base[:700] *= 1 - top
    if T["s4m1"] <= t < T["s4end"] + 9 / FPS:
        base *= 0.48
    d = danger_amt(t)
    if d > 0:
        beat = 0.5 + 0.5 * math.sin(t * 2 * math.pi * 2.0)
        add_light(base, RED * (0.25 + 0.35 * beat) * d, EDGE)
    fr = pulses(t, FLASH_RED, 0.10)
    f0 = T["s2f"]
    if f0 <= t < T["s3a"] - 0.2:
        fr += 0.35 * (1.0 if int((t - f0) * 6) % 3 == 0 else 0.0) * (1 if t < f0 + 2.0 else 0.4)
    if fr > 0:
        add_light(base, RED * 0.55 * fr, 0.35 + 0.65 * EDGE)
    fw = pulses(t, FLASH_WHITE, 0.05)
    if fw > 0:
        base += 0.35 * fw
    if t < T["s2box"] + 0.05:
        overlay_scene1(base, t)
    elif t < T["s3a"] + 0.2:
        overlay_scene2(base, t)
    elif t < T["s4m1"]:
        overlay_scene3(base, t)
    else:
        overlay_scene4(base, t)
    return base


def render(f):
    t = f / FPS
    base = compose(t)
    hits = [(T["s1f"], 16), (T["s2f"], 20), (T["s2f"] + 0.25, 8)]
    shake = sum(a * math.exp(-(t - h) / 0.12) for h, a in hits if t >= h)
    if shake > 0.6:
        r = np.random.default_rng(f)
        base = np.roll(np.roll(base, int(r.normal(0, shake)), 0), int(r.normal(0, shake)), 1)
    base *= VIGNETTE[..., None]
    grain(base, f, 0.022)
    # final fade to black over the last second; the last frame is pure black
    fade = 1 - ease_io((t - (DUR - 1.0)) / (1.0 - 1 / FPS))
    base *= fade
    return (np.clip(base, 0, 1) * 255).astype(np.uint8).tobytes()


def init(frames):
    global FRAMES
    FRAMES = frames


def main():
    frames, audio, out = sys.argv[1], sys.argv[2], sys.argv[3]
    init(frames)
    if len(sys.argv) > 4 and sys.argv[4] == "--preview":
        for f in map(int, sys.argv[5].split(",")):
            Image.frombytes("RGB", (W, H), render(f)).save(f"{out}_{f:04d}.png")
        return
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", audio,
           "-c:v", "libx264", "-preset", "slow", "-crf", "19", "-maxrate", "9M", "-bufsize", "18M",
           "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-t", "%.3f" % DUR, out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(4, initializer=init, initargs=(frames,)) as pool:
        for i, fr in enumerate(pool.imap(render, range(NF), chunksize=4)):
            p.stdin.write(fr)
            if i % 100 == 0:
                print("frame", i, flush=True)
    p.stdin.close()
    p.wait()
    print("done", out)


if __name__ == "__main__":
    main()
