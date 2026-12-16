"""Frame renderer for the UiTM PERLIS SAFETY ALERT intro.

1080x1920 (9:16), 30 fps, 450 frames = 15 s. Frames are piped to ffmpeg as raw RGB.
Usage: python3 render.py audio.wav out.mp4 [--preview f1,f2,...]
"""
import math
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS, NF = 1080, 1920, 30, 450
BEAT_F = 15                                   # 120 BPM -> one beat every 15 frames
RED = np.array([0.88, 0.04, 0.06], np.float32)
RED_RGB = (225, 10, 16)
WHITE = (245, 245, 245)
FONT_DIR = "/usr/share/fonts/opentype/inter/"
F_BLACK = FONT_DIR + "InterDisplay-Black.otf"
F_BOLD = FONT_DIR + "Inter-Bold.otf"
F_SEMI = FONT_DIR + "Inter-SemiBold.otf"
F_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


# ------------------------------------------------------------------ helpers
def ease_out(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def ease_io(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def clamp01(x):
    return min(max(x, 0.0), 1.0)


@lru_cache(maxsize=None)
def font(path, size):
    return ImageFont.truetype(path, size)


@lru_cache(maxsize=None)
def text_rgba(text, path, size, fill=WHITE, tracking=0):
    """Text as float RGBA array (premultiplied not needed; alpha separate)."""
    f = font(path, size)
    if tracking == 0:
        x0, y0, x1, y1 = f.getbbox(text)
        im = Image.new("RGBA", (x1 - x0 + 4, y1 - y0 + 4), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((2 - x0, 2 - y0), text, font=f, fill=fill)
    else:
        widths = [f.getlength(c) for c in text]
        tw = int(sum(widths) + tracking * (len(text) - 1)) + 4
        asc, desc = f.getmetrics()
        im = Image.new("RGBA", (tw, asc + desc + 4), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        x = 2
        for c, w in zip(text, widths):
            d.text((x, 2), c, font=f, fill=fill)
            x += w + tracking
        bb = im.getbbox()
        im = im.crop((bb[0] - 2, bb[1] - 2, bb[2] + 2, bb[3] + 2))
    return np.asarray(im, np.float32) / 255.0


def fit_size(text, path, width, start=400):
    s = start
    while s > 10:
        x0, _, x1, _ = font(path, s).getbbox(text)
        if x1 - x0 <= width:
            return s
        s -= 2
    return s


def over(base, rgba, cx, cy, opacity=1.0, scale=1.0, anchor="c"):
    """Alpha-composite rgba (h,w,4 float) onto base, centred at (cx,cy)."""
    if opacity <= 0.001:
        return
    if abs(scale - 1.0) > 1e-3:
        h, w = rgba.shape[:2]
        im = Image.fromarray((rgba * 255).astype(np.uint8), "RGBA")
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
        rgba = np.asarray(im, np.float32) / 255.0
    h, w = rgba.shape[:2]
    if anchor == "c":
        x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    elif anchor == "l":
        x0, y0 = int(round(cx)), int(round(cy - h / 2))
    else:  # right
        x0, y0 = int(round(cx - w)), int(round(cy - h / 2))
    bx0, by0, bx1, by1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if bx0 >= bx1 or by0 >= by1:
        return
    src = rgba[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0]
    a = src[..., 3:4] * opacity
    dst = base[by0:by1, bx0:bx1]
    dst *= 1 - a
    dst += src[..., :3] * a


def add_light(base, rgb, mask):
    base += mask[..., None] * np.asarray(rgb, np.float32)


def glow_of(rgba, radius, color):
    """Blurred coloured glow (RGBA float) for a text layer, padded."""
    pad = radius * 3
    h, w = rgba.shape[:2]
    a = Image.fromarray((rgba[..., 3] * 255).astype(np.uint8), "L")
    canvas = Image.new("L", (w + 2 * pad, h + 2 * pad), 0)
    canvas.paste(a, (pad, pad))
    canvas = canvas.filter(ImageFilter.GaussianBlur(radius))
    g = np.asarray(canvas, np.float32) / 255.0
    out = np.zeros(g.shape + (4,), np.float32)
    out[..., :3] = np.asarray(color, np.float32)
    out[..., 3] = g
    return out


# ------------------------------------------------------------------ global effects
VIGNETTE = 1 - 0.75 * np.clip(((XX - W / 2) / (W * 0.75)) ** 2 + ((YY - H / 2) / (H * 0.62)) ** 2, 0, 1)
SCAN = np.where((YY.astype(int) % 4) < 2, 1.0, 0.9).astype(np.float32)


def grain(base, f, amt=0.035):
    r = np.random.default_rng(1000 + f)
    n = r.standard_normal((H // 2, W // 2), dtype=np.float32)
    n = np.repeat(np.repeat(n, 2, 0), 2, 1)
    base += n[..., None] * amt


def chroma(base, px):
    if px <= 0:
        return base
    out = base.copy()
    out[:, px:, 0] = base[:, :-px, 0]
    out[:, :-px, 2] = base[:, px:, 2]
    return out


def glitch(base, f, strength):
    """Horizontal slice displacement + RGB split. strength 0..1."""
    if strength <= 0.01:
        return base
    r = np.random.default_rng(5000 + f)
    out = chroma(base, int(4 + 22 * strength))
    for _ in range(int(3 + 12 * strength)):
        y0 = int(r.integers(0, H - 10))
        hh = int(r.integers(6, 30 + int(140 * strength)))
        dx = int(r.normal(0, 70 * strength))
        out[y0:y0 + hh] = np.roll(out[y0:y0 + hh], dx, axis=1)
        if r.random() < 0.3:
            out[y0:y0 + hh] *= np.array([1.3, 0.7, 0.7], np.float32)
    if r.random() < 0.5 * strength:  # digital block noise
        for _ in range(int(6 * strength) + 1):
            bx, by = int(r.integers(0, W - 120)), int(r.integers(0, H - 40))
            out[by:by + int(r.integers(8, 40)), bx:bx + int(r.integers(40, 260))] = r.random(3).astype(np.float32) * [1, 0.3, 0.3]
    return out


def background(f, red_amt=0.25):
    base = np.empty((H, W, 3), np.float32)
    base[:] = (0.018, 0.018, 0.026)
    # faint technical grid
    grid = ((XX.astype(int) % 90) == 0) | ((YY.astype(int) % 90) == 0)
    base[grid] += 0.022
    # red ambient glow from below
    glow = np.exp(-(((XX - W / 2) / 700) ** 2 + ((YY - H * 1.05) / 900) ** 2))
    add_light(base, RED * red_amt, glow)
    return base


def beacon(base, f, cx, cy, speed, amt, phase=0.0):
    """Rotating emergency beacon light sweeping the frame."""
    ang = np.arctan2(YY - cy, XX - cx)
    a = f / FPS * speed * 2 * np.pi + phase
    d = np.cos(ang - a)
    beam = np.clip(d, 0, 1) ** 10
    dist = np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2)
    fall = np.exp(-dist / 1500)
    add_light(base, RED * amt, beam * fall)


def hazard_band(base, y, h, f, speed=6, alpha=1.0):
    """Diagonal red/black hazard stripes."""
    y0, y1 = max(int(y), 0), min(int(y + h), H)
    if y1 <= y0:
        return
    xs = XX[y0:y1] + YY[y0:y1] + f * speed
    stripe = ((xs // 60).astype(int) % 2 == 0).astype(np.float32)
    col = stripe[..., None] * RED + (1 - stripe[..., None]) * np.float32(0.02)
    base[y0:y1] = base[y0:y1] * (1 - alpha) + col * alpha


def finish(base, f, grain_amt=0.035):
    base *= VIGNETTE[..., None]
    base *= SCAN[..., None]
    grain(base, f, grain_amt)
    return base


# ------------------------------------------------------------------ HUD
def timecode(f):
    s = f / FPS
    return "%02d:%02d:%02d" % (int(s) // 60, int(s) % 60, f % FPS)


def hud(base, f, live_label="EMERGENCY BROADCAST", alpha=1.0):
    blink = (f // 10) % 2 == 0
    dot = text_rgba("●", F_MONO, 34, RED_RGB)
    over(base, dot, 84, 182, alpha if blink else alpha * 0.25)
    over(base, text_rgba(live_label, F_MONO, 30, WHITE, 2), 112, 182, alpha, anchor="l")
    over(base, text_rgba("TC " + timecode(f), F_MONO, 28, (200, 200, 200), 2), W - 72, 182, alpha * 0.85, anchor="r")
    # thin rules
    base[214:216, 72:W - 72] = base[214:216, 72:W - 72] * (1 - 0.35 * alpha) + 0.35 * alpha
    # corner brackets
    for (x, y, sx, sy) in [(48, 120, 1, 1), (W - 48, 120, -1, 1), (48, H - 120, 1, -1), (W - 48, H - 120, -1, -1)]:
        xa, xb = sorted([x, x + sx * 70])
        ya, yb = sorted([y, y + sy * 70])
        base[y - 2 if sy > 0 else y - 1:y + 2 if sy > 0 else y + 3, xa:xb] = 0.85 * alpha + base[y - 2 if sy > 0 else y - 1:y + 2 if sy > 0 else y + 3, xa:xb] * (1 - alpha)
        base[ya:yb, x - 2 if sx > 0 else x - 1:x + 2 if sx > 0 else x + 3] = 0.85 * alpha + base[ya:yb, x - 2 if sx > 0 else x - 1:x + 2 if sx > 0 else x + 3] * (1 - alpha)


TICKER = "UiTM PERLIS SAFETY ALERT   ///   SAFETY AWARENESS   ///   IDENTIFY  •  UNDERSTAND  •  RECOMMEND   ///   "


@lru_cache(maxsize=None)
def ticker_strip():
    t = text_rgba(TICKER * 3, F_MONO, 30, WHITE, 3)
    return t


def ticker(base, f, y=H - 300, alpha=1.0):
    band = base[y - 34:y + 34]
    band *= 1 - 0.85 * alpha
    band += RED * 0.85 * alpha
    strip = ticker_strip()
    period = text_rgba(TICKER, F_MONO, 30, WHITE, 3).shape[1] + 3
    x = -((f * 7) % period)
    over(base, strip, x, y, alpha, anchor="l")
    lab = np.zeros((68, 210, 4), np.float32)
    lab[..., :3] = 0.97
    lab[..., 3] = 1
    over(base, lab, 0, y, alpha, anchor="l")
    over(base, text_rgba("ALERT", F_BLACK, 40, RED_RGB, 4), 105, y, alpha)


# ------------------------------------------------------------------ scene 1: 0-3 s
def scene_opening(f):
    base = np.zeros((H, W, 3), np.float32)
    if f < 6:
        return base, 0.0
    base[:] = 0.01
    t = f - 6
    # flash pulses on each alert burst (frames 6, 28, 51)
    bursts = [6, 28, 51]
    flash = 0.0
    for b in bursts:
        if f >= b:
            flash = max(flash, math.exp(-(f - b) / 4.0))
    # strobe while tone is on
    on = any(b <= f < b + 17 for b in bursts) or (51 <= f < 74)
    strobe = 1.0 if on and (f // 3) % 2 == 0 else 0.35
    beacon(base, f, -100, 260, 0.9, 1.4 * strobe)
    beacon(base, f, W + 100, H - 260, 0.9, 1.4 * strobe, math.pi)
    full = np.exp(-(((XX - W / 2) / 800) ** 2 + ((YY - H / 2) / 1100) ** 2))
    add_light(base, RED * (0.6 * flash + 0.12 * strobe), full)
    # hazard bands slide in
    k = ease_out((f - 6) / 12)
    hazard_band(base, -90 + 90 * k, 70, f, 8, 0.9)
    hazard_band(base, H - 70 * k, 70, f, -8, 0.9)
    hud(base, f, "EMERGENCY BROADCAST", ease_out((f - 10) / 8))
    # warning triangle
    tri = warning_icon(260)
    tri_a = 0.85 if (f // 4) % 2 == 0 or f > 74 else 0.4
    over(base, tri, W / 2, 610, clamp01((f - 6) / 3) * tri_a, 1.0 + 0.25 * math.exp(-(f - 6) / 5))
    # ATTENTION! ATTENTION!
    size = fit_size("ATTENTION!", F_BLACK, 900)
    att_w = text_rgba("ATTENTION!", F_BLACK, size, WHITE)
    att_r = text_rgba("ATTENTION!", F_BLACK, size, RED_RGB)
    for i, (b, y) in enumerate([(6, 900), (28, 1080)]):
        if f < b:
            continue
        a = 1.0
        if f < b + 6:  # flicker in
            a = [1, 0.2, 1, 0.5, 1, 1][f - b]
        blinkon = ((f - b) // 4) % 2 == 0 if f >= 51 else True
        layer = att_r if (i == 1 and blinkon) or (i == 0 and not blinkon) else att_w
        sc = 1 + 0.18 * math.exp(-(f - b) / 3)
        over(base, glow_of_cached("ATTENTION!", size, 22, i), W / 2, y, 0.7 * a, sc)
        over(base, layer, W / 2, y, a, sc)
    over(base, text_rgba("PLEASE STAND BY FOR AN IMPORTANT SAFETY MESSAGE", F_SEMI, 30, (230, 230, 230), 3), W / 2, 1230,
         clamp01((f - 40) / 8) * (0.9 if (f // 6) % 4 else 0.5))
    g = 0.0
    if f >= 80:
        g = (f - 80) / 10
    g = max(g, 0.7 * math.exp(-(f - 6) / 2.0), 0.5 * math.exp(-abs(f - 28) / 1.5))
    return base, g


@lru_cache(maxsize=None)
def glow_of_cached(text, size, radius, which):
    return glow_of(text_rgba(text, F_BLACK, size, WHITE), radius, RED * 1.3)


@lru_cache(maxsize=None)
def warning_icon(size, symbol="!", stroke=None, fill=None):
    """Warning triangle (red frame, dark core, white pictogram)."""
    S = size * 2
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pad = S * 0.04
    top, bl, br = (S / 2, pad + S * 0.04), (pad, S - pad - S * 0.1), (S - pad, S - pad - S * 0.1)
    d.polygon([top, bl, br], fill=RED_RGB)
    k = 0.16
    cx, cy = S / 2, (top[1] + bl[1] * 2) / 3
    inner = [(cx + (x - cx) * (1 - k * 1.4), cy + (y - cy) * (1 - k * 1.4)) for x, y in (top, bl, br)]
    d.polygon(inner, fill=(18, 18, 22, 255))
    ic = (cx, cy + S * 0.05)
    u = S * 0.075
    wcol = (245, 245, 245, 255)
    if symbol == "!":
        d.rounded_rectangle([ic[0] - u * 0.55, ic[1] - u * 2.6, ic[0] + u * 0.55, ic[1] + u * 0.6], radius=u * 0.4, fill=wcol)
        d.ellipse([ic[0] - u * 0.65, ic[1] + u * 1.2, ic[0] + u * 0.65, ic[1] + u * 2.5], fill=wcol)
    elif symbol == "bolt":
        pts = [(0.35, -2.9), (-1.4, 0.4), (-0.1, 0.4), (-0.7, 2.7), (1.4, -0.7), (0.1, -0.7), (0.9, -2.9)]
        d.polygon([(ic[0] + x * u, ic[1] + y * u) for x, y in pts], fill=wcol)
    elif symbol == "flame":
        def drop(cx0, cy0, r, m, sx=1.0):
            pts = []
            for i in range(160):
                th = i / 160 * 2 * math.pi
                x = r * math.sin(th) * abs(math.sin(th / 2)) ** m * sx
                y = -r * math.cos(th) * 1.0
                pts.append((cx0 + x * u, cy0 + y * u))
            return pts
        d.polygon(drop(ic[0], ic[1] - u * 0.1, 2.4, 1.3), fill=wcol)
        d.polygon(drop(ic[0] + u * 0.2, ic[1] + u * 1.05, 1.15, 1.3, 0.85), fill=(18, 18, 22, 255))
    elif symbol == "waves":
        for row in range(3):
            pts = [(ic[0] + (x / 20 - 1) * 2.2 * u, ic[1] + (row - 1) * 1.25 * u + math.sin(x / 20 * 2 * math.pi) * 0.4 * u)
                   for x in range(41)]
            d.line(pts, fill=wcol, width=int(u * 0.45), joint="curve")
    elif symbol == "flask":
        pts = [(-0.5, -2.6), (0.5, -2.6), (0.5, -0.9), (1.9, 1.9), (-1.9, 1.9), (-0.5, -0.9)]
        d.polygon([(ic[0] + x * u, ic[1] + y * u + u * 0.3) for x, y in pts], outline=wcol, width=int(u * 0.35))
        pts = [(-1.15, 0.6), (1.15, 0.6), (1.75, 1.75), (-1.75, 1.75)]
        d.polygon([(ic[0] + x * u, ic[1] + y * u + u * 0.3) for x, y in pts], fill=wcol)
    elif symbol == "fall":
        d.rectangle([ic[0] - u * 1.1, ic[1] - u * 2.6, ic[0] + u * 1.1, ic[1] - u * 0.6], fill=wcol)
        d.polygon([(ic[0] - u * 1.2, ic[1] - u * 0.1), (ic[0] + u * 1.2, ic[1] - u * 0.1), (ic[0], ic[1] + u * 1.4)], fill=wcol)
        d.rectangle([ic[0] - u * 2.0, ic[1] + u * 1.9, ic[0] + u * 2.0, ic[1] + u * 2.4], fill=wcol)
    im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


# ------------------------------------------------------------------ scene 2: 3-7 s (f90-209)
TITLE_Y = {"pre": 650, "uitm": 790, "safety": 990, "alert": 1210, "sub": 1380}


@lru_cache(maxsize=None)
def title_layers():
    L = {}
    s = fit_size("UiTM PERLIS", F_BLACK, 860)
    L["uitm"] = text_rgba("UiTM PERLIS", F_BLACK, s, WHITE)
    s2 = fit_size("SAFETY", F_BLACK, 920)
    L["safety"] = text_rgba("SAFETY", F_BLACK, s2, RED_RGB)
    L["safety_glow"] = glow_of(L["safety"], 28, RED * 1.2)
    a = text_rgba("ALERT", F_BLACK, int(s2 * 0.62), WHITE, 18)
    box = np.zeros((a.shape[0] + 60, a.shape[1] + 110, 4), np.float32)
    box[..., :3] = RED
    box[..., 3] = 1
    oy, ox = 30, 55
    sub = box[oy:oy + a.shape[0], ox:ox + a.shape[1]]
    sub[..., :3] = sub[..., :3] * (1 - a[..., 3:4]) + a[..., :3] * a[..., 3:4]
    L["alert"] = box
    L["alert_glow"] = glow_of(box, 30, RED)
    L["pre"] = text_rgba("SAFETY AWARENESS BROADCAST", F_MONO, 32, (235, 235, 235), 6)
    L["sub"] = text_rgba("IDENTIFY  •  UNDERSTAND  •  RECOMMEND", F_SEMI, 34, (210, 210, 210), 4)
    return L


def draw_title(base, f, f0, scan=True, scale=1.0, alpha=1.0):
    """Title with top-down scan reveal starting at frame f0."""
    L = title_layers()
    layer = np.zeros((H, W, 3), np.float32)
    mask_layer = np.zeros((H, W), np.float32)
    tmp = np.zeros((H, W, 4), np.float32)
    order = [("pre", 0), ("uitm", 4), ("safety_glow", 8), ("safety", 8), ("alert_glow", 14), ("alert", 14), ("sub", 22)]
    for key, delay in order:
        ykey = key.replace("_glow", "")
        el = L[key]
        a = clamp01((f - f0 - delay) / 4)
        if a <= 0:
            continue
        dy = (1 - ease_out((f - f0 - delay) / 10)) * 40
        cy = H / 2 + (TITLE_Y[ykey] - H / 2) * scale + dy
        rgb_tmp = tmp[..., :3]
        # draw into temp with its own alpha for later masking
        over(rgb_tmp, el, W / 2, cy, a * (0.8 if "glow" in key else 1.0), scale)
        al = np.zeros((H, W, 3), np.float32)
        a_el = el.copy()
        a_el[..., :3] = 1
        over(al, a_el, W / 2, cy, a * (0.8 if "glow" in key else 1.0), scale)
        tmp[..., 3] = 1 - (1 - tmp[..., 3]) * (1 - al[..., 0])
    if scan:
        sy = 480 + (H * 0.55) * ease_io((f - f0) / 26)
        m = np.clip((sy - YY) / 30 + 1, 0, 1) if f - f0 < 26 else 1.0
    else:
        m = 1.0
    a = tmp[..., 3] * m * alpha
    # tmp rgb is "over black" premultiplied-ish: unpremultiply by alpha approx
    base *= 1 - a[..., None]
    base += tmp[..., :3] * (m * alpha if np.ndim(m) == 0 else (m * alpha)[..., None])
    # scan line
    if scan and 0 <= f - f0 < 30:
        sy = 480 + (H * 0.55) * ease_io((f - f0) / 26)
        line = np.exp(-((YY - sy) / 4) ** 2) + 0.4 * np.exp(-((YY - sy) / 40) ** 2)
        add_light(base, np.array([1.0, 0.35, 0.35], np.float32) * (1 - clamp01((f - f0 - 24) / 6)), line)


def scene_title(f):
    base = background(f, 0.3)
    beacon(base, f, W / 2, -200, 0.35, 0.35)
    hazard_band(base, 0, 26, f, 4, 0.9)
    hazard_band(base, H - 26, 26, f, -4, 0.9)
    hud(base, f, "LIVE  •  SAFETY ALERT")
    lf = f - 90
    scale = 1.0 + 0.035 * ease_io(lf / 120)
    draw_title(base, f, 92, True, scale)
    # targeting brackets snap around title block
    k = ease_out((lf - 18) / 10)
    if k > 0:
        x0, x1 = 60 - 30 * (1 - k), W - 60 + 30 * (1 - k)
        y0, y1 = 590 - 30 * (1 - k), 1430 + 30 * (1 - k)
        for (x, y, sx, sy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
            x, y = int(x), int(y)
            xa, xb = sorted([x, x + sx * 50])
            ya, yb = sorted([y, y + sy * 50])
            base[y - 2:y + 2, xa:xb] = RED * 1.1
            base[ya:yb, x - 2:x + 2] = RED * 1.1
    ticker(base, f, H - 300, ease_out((lf - 30) / 12))
    # glitch moments
    g = 0.9 * math.exp(-max(lf, 0) / 3.0)
    for gf in (51, 84, 106):
        if 0 <= lf - gf < 4:
            g = max(g, [0.55, 0.35, 0.2, 0.08][lf - gf])
    if lf >= 112:
        g = max(g, (lf - 112) / 8 * 0.9)
    return base, g


# ------------------------------------------------------------------ scene 3: 7-12 s (f210-359)
SHOTS = [
    ("ELECTRICAL HAZARD", "bolt", "CAM 01", 0),
    ("SLIP HAZARD", "waves", "CAM 02", 1),
    ("FIRE HAZARD", "flame", "CAM 03", 2),
    ("CHEMICAL HAZARD", "flask", "CAM 04", 3),
    ("FALLING OBJECTS", "fall", "CAM 05", 4),
    ("GENERAL HAZARD", "!", "CAM 06", 5),
]


@lru_cache(maxsize=None)
def environment(idx):
    """Blurred, moody interior plate (corridor / workshop / lab) for a CCTV shot."""
    r = np.random.default_rng(idx + 40)
    S = 2  # draw at half res then upscale for softness
    w, h = W // S, H // S
    im = Image.new("RGB", (w, h), (8, 9, 12))
    d = ImageDraw.Draw(im)
    vx, vy = w * r.uniform(0.35, 0.65), h * r.uniform(0.38, 0.5)
    tint = [(70, 80, 90), (60, 70, 80), (95, 70, 55), (60, 80, 75), (80, 78, 72), (70, 70, 80)][idx]
    t = np.array(tint)
    # floor, walls, ceiling
    d.polygon([(0, h), (w, h), (vx + 60, vy + 40), (vx - 60, vy + 40)], fill=tuple((t * 0.55).astype(int)))
    d.polygon([(0, 0), (0, h), (vx - 60, vy + 40), (vx - 60, vy - 50)], fill=tuple((t * 0.32).astype(int)))
    d.polygon([(w, 0), (w, h), (vx + 60, vy + 40), (vx + 60, vy - 50)], fill=tuple((t * 0.25).astype(int)))
    d.polygon([(0, 0), (w, 0), (vx + 60, vy - 50), (vx - 60, vy - 50)], fill=tuple((t * 0.18).astype(int)))
    d.rectangle([vx - 60, vy - 50, vx + 60, vy + 40], fill=tuple((t * 0.9).astype(int)))
    # receding ceiling lights and floor reflections
    for k in range(9):
        p = 0.12 + k * 0.105
        z = (1 - p) ** 2.2
        cx = vx
        y = vy - 50 - (vy - 50) * z
        lw = 30 + 260 * z
        d.rectangle([cx - lw / 2, y, cx + lw / 2, y + 6 + 30 * z], fill=(235, 238, 240))
        fy = vy + 40 + (h - vy - 40) * z
        d.rectangle([cx - lw / 2.2, fy - 4 - 14 * z, cx + lw / 2.2, fy], fill=tuple((t * 1.1).astype(int)))
    # wall doors / shelving / pipes
    for k in range(6):
        p = 0.15 + k * 0.14
        z = (1 - p) ** 2
        x = vx - 60 - (vx - 60) * z
        y0 = vy - 50 - (vy - 50) * z * 0.7
        y1 = vy + 40 + (h - vy - 40) * z * 0.9
        d.rectangle([x, y0, x + 10 + 60 * z, y1], fill=tuple((t * 0.5).astype(int)))
        x = vx + 60 + (w - vx - 60) * z
        d.line([(x, y0), (x, y1)], fill=tuple((t * 0.65).astype(int)), width=int(3 + 14 * z))
    # long pipe on ceiling
    d.line([(0, h * 0.12), (vx - 60, vy - 40)], fill=tuple((t * 0.6).astype(int)), width=18)
    im = im.filter(ImageFilter.GaussianBlur(6)).resize((W + 160, H + 280), Image.BICUBIC)
    a = np.asarray(im, np.float32) / 255.0
    lum = a.mean(axis=2, keepdims=True)
    a = a * 0.5 + lum * 0.5                      # desaturate (CCTV / cinematic grade)
    a *= np.array([0.95, 1.0, 1.08], np.float32)  # cool shadows
    return a, (vx * S + 80, vy * S + 140)


def shot_fx(base, f, sym, lf, ox, oy):
    """Hazard-specific atmosphere: sparks, embers, shimmer, drips."""
    r = np.random.default_rng(f * 7 + 3)
    cx, cy = W / 2 + ox, 1010 + oy
    if sym == "bolt":
        if r.random() < 0.55:
            for _ in range(40):
                a = r.uniform(-math.pi, 0.3)
                l = r.uniform(30, 240)
                x0, y0 = cx + 260, 760
                x1, y1 = x0 + math.cos(a) * l, y0 - math.sin(a) * l * -1 + r.uniform(0, 160)
                n = 12
                for i in range(n):
                    x = int(x0 + (x1 - x0) * i / n)
                    y = int(y0 + (y1 - y0) * i / n)
                    if 0 <= x < W - 4 and 0 <= y < H - 4:
                        base[y:y + 4, x:x + 4] += np.array([1.0, 0.85, 0.6], np.float32) * (1 - i / n)
            flash = np.exp(-(((XX - (cx + 260)) / 180) ** 2 + ((YY - 760) / 180) ** 2))
            add_light(base, np.array([0.8, 0.75, 1.0], np.float32) * r.uniform(0.4, 1.0), flash)
    elif sym == "flame":
        glow = np.exp(-(((XX - cx) / 520) ** 2 + ((YY - (H - 250)) / 700) ** 2))
        flick = 0.75 + 0.25 * math.sin(f * 1.7) * math.sin(f * 0.9)
        add_light(base, np.array([1.0, 0.35, 0.05], np.float32) * 0.9 * flick, glow)
        for i in range(70):
            rr = np.random.default_rng(i + 900)
            x = rr.uniform(0, W) + math.sin(f * 0.2 + i) * 30
            y = (rr.uniform(0, H) - lf * rr.uniform(8, 22)) % H
            s = int(rr.uniform(3, 8))
            base[int(y):int(y) + s, int(x):int(x) + s] += np.array([1.0, 0.55, 0.15], np.float32) * rr.uniform(0.5, 1.0)
    elif sym == "waves":
        y0 = 1350
        yy, xx = YY[y0:], XX[y0:]
        ripple = np.sin(yy / 9 + np.sin(xx / 140 + f * 0.15) * 3 + f * 0.5) * 0.5 + 0.5
        streak = np.exp(-((xx - W / 2 - 60 * math.sin(f * 0.1)) / 160) ** 2)
        shimmer = ripple ** 3 * streak * np.clip((yy - y0) / 250, 0, 1)
        base[y0:] += shimmer[..., None] * np.array([0.30, 0.36, 0.42], np.float32)
    elif sym == "flask":
        for i in range(10):
            rr = np.random.default_rng(i + 300)
            x = int(rr.uniform(80, W - 80))
            y = int((rr.uniform(0, H) + lf * rr.uniform(18, 30)) % H)
            base[y:y + 26, x:x + 7] += np.array([0.55, 0.85, 0.6], np.float32) * 0.6
    elif sym == "fall":
        drop = clamp01(lf / 12)
        y = int(-120 + drop * 900)
        base[max(y, 0):max(y + 70, 0), 540 + 230:540 + 330] += 0.25
    elif sym == "!":
        if (lf // 3) % 2 == 0:
            add_light(base, RED * 0.35, np.ones((H, W), np.float32))


def cctv_shot(f, idx, lf, dim=1.0):
    label, sym, cam, envi = SHOTS[idx]
    env, (vx, vy) = environment(envi)
    # slow push-in + handheld drift
    z = 1.0 + 0.06 * lf / 15
    ox = math.sin(f * 0.21 + idx) * 10
    oy = math.cos(f * 0.17 + idx) * 8
    eh, ew = env.shape[:2]
    cw, ch = int(W / z), int(H / z)
    x0 = int((ew - cw) / 2 + ox)
    y0 = int((eh - ch) / 2 + oy)
    crop = env[y0:y0 + ch, x0:x0 + cw]
    if cw != W:
        crop = np.asarray(Image.fromarray((np.clip(crop, 0, 1) * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), np.float32) / 255.0
    base = crop.copy() * 0.85
    shot_fx(base, f, sym, lf, ox, oy)
    base *= dim
    # pictogram with reticle lock
    icon = warning_icon(420, sym)
    lock = ease_out(lf / 7)
    show = 1.0 if dim >= 1 else 0.0
    over(base, icon, W / 2 - ox * 0.5, 1000 - oy * 0.5, show * clamp01(lf / 2), 1.15 - 0.15 * lock)
    bx = 300 + 160 * (1 - lock)
    by = 300 + 160 * (1 - lock)
    cx, cy = W / 2, 1000
    col = RED * 1.15 if lock > 0.98 else np.array([0.95, 0.95, 0.95], np.float32)
    for (sx, sy) in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
        x, y = int(cx + sx * bx), int(cy + sy * by)
        xa, xb = sorted([x, x - sx * 70])
        ya, yb = sorted([y, y - sy * 70])
        base[y - 3:y + 3, xa:xb] = col
        base[ya:yb, x - 3:x + 3] = col
    base[int(cy) - 1:int(cy) + 1, int(cx - 40):int(cx - 14)] = col
    base[int(cy) - 1:int(cy) + 1, int(cx + 14):int(cx + 40)] = col
    if not show:
        over(base, text_rgba(label, F_MONO, 28, RED_RGB, 4), 84, 352, 0.9, anchor='l')
    # CCTV overlay
    over(base, text_rgba("● REC", F_MONO, 30, RED_RGB, 2), 84, 260, 1.0 if (f // 8) % 2 == 0 else 0.3, anchor="l")
    over(base, text_rgba(cam, F_MONO, 30, WHITE, 3), W - 84, 260, 0.9, anchor="r")
    over(base, text_rgba("HAZARD SCAN IN PROGRESS", F_MONO, 26, (200, 200, 200), 4), 84, 306, 0.8, anchor="l")
    tag = text_rgba(label, F_BLACK, 54, WHITE, 3)
    bar = np.zeros((tag.shape[0] + 30, tag.shape[1] + 50, 4), np.float32)
    bar[..., :3] = RED
    bar[..., 3] = 0.95
    k = ease_out((lf - 2) / 6)
    over(base, bar, W / 2, 1335, k * show)
    over(base, tag, W / 2, 1335, k * show)
    status = "SCANNING" + "." * (1 + (lf // 3) % 3) if lock < 0.98 else "HAZARD IDENTIFIED"
    over(base, text_rgba(status, F_MONO, 28, (235, 235, 235) if lock < 0.98 else RED_RGB, 4), W / 2, 1420, 0.9 * show)
    return base


def scene_investigation(f):
    lf = f - 210
    shot = lf // BEAT_F
    slf = lf % BEAT_F
    idx = shot % len(SHOTS)
    texts = [("ONE HAZARD.", 45), ("ONE RISK.", 75), ("ONE SOLUTION.", 105)]
    dim = 1.0 if lf < 45 else 0.42
    base = cctv_shot(f, idx, slf, dim)
    hud(base, f, "LIVE  •  SAFETY INVESTIGATION", 0.9)
    # statement overlay
    if lf >= 45:
        panel = np.exp(-((YY - 960) / 520) ** 2) * 0.55 * ease_out((lf - 45) / 6)
        base *= 1 - panel[..., None]
    for i, (t, t0) in enumerate(texts):
        if lf < t0:
            continue
        p = lf - t0
        col = RED_RGB if i == 2 else WHITE
        s = 150 if i < 2 else fit_size("ONE SOLUTION.", F_BLACK, 940, 150)
        layer = text_rgba(t, F_BLACK, s, col)
        sc = 1 + 0.35 * math.exp(-p / 2.5)
        a = 1.0 if p > 2 else [0.3, 1.0, 0.6][p]
        y = [760, 960, 1160][i]
        if i == 2:
            over(base, glow_of(layer, 24, RED * 1.2) if p < 1 else glow_cache_sol(s), W / 2, y, 0.8)
        over(base, layer, W / 2, y, a, sc)
    # cut flash
    flash = math.exp(-slf / 1.2) * (0.5 if lf < 45 else 0.18)
    if lf > 0:
        base += flash
    g = 0.0
    if slf < 3 and lf > 0:
        g = [0.45, 0.2, 0.05][slf] * (1.0 if lf < 45 else 0.35)
    if lf >= 141:
        g = max(g, (lf - 141) / 8 * 0.9)
    return base, g


@lru_cache(maxsize=None)
def glow_cache_sol(s):
    return glow_of(text_rgba("ONE SOLUTION.", F_BLACK, s, RED_RGB), 24, RED * 1.2)


# ------------------------------------------------------------------ scene 4: 12-15 s (f360-449)
LINES = [("01", "IDENTIFY", "THE HAZARD."), ("02", "UNDERSTAND", "THE RISK."), ("03", "RECOMMEND", "THE FIX.")]


@lru_cache(maxsize=None)
def line_layers(i):
    num, a, b = LINES[i]
    full = a + " " + b
    s = 96
    while font(F_BLACK, s).getlength(full) > 880:
        s -= 2
    la = text_rgba(a, F_BLACK, s, RED_RGB)
    lb = text_rgba(b, F_BLACK, s, WHITE)
    space = int(font(F_BLACK, s).getlength(" "))
    h = max(la.shape[0], lb.shape[0])
    out = np.zeros((h, la.shape[1] + space + lb.shape[1], 4), np.float32)
    out[h - la.shape[0]:, :la.shape[1]] = la
    out[h - lb.shape[0]:, la.shape[1] + space:] = lb
    n = text_rgba(num, F_MONO, 34, WHITE, 2)
    return out, n


def scene_outro(f):
    lf = f - 360
    base = background(f, 0.22)
    beacon(base, f, W / 2, -200, 0.35, 0.25)
    hazard_band(base, 0, 26, f, 4, 0.9)
    hazard_band(base, H - 26, 26, f, -4, 0.9)
    hud(base, f, "LIVE  •  SAFETY ALERT")
    over(base, text_rgba("SAFETY AUDIT PROTOCOL", F_MONO, 30, (220, 220, 220), 8), W / 2, 590, ease_out(lf / 6))
    w = int(700 * ease_out(lf / 10))
    base[636:640, W // 2 - w // 2:W // 2 + w // 2] = RED
    out_k = ease_io((lf - 60) / 9)          # lines leave 14.0 s
    for i in range(3):
        t0 = i * BEAT_F
        p = lf - t0
        if p < 0:
            continue
        txt, num = line_layers(i)
        y = 820 + i * 210
        slide = (1 - ease_out(p / 7)) * 160
        a = clamp01(p / 3) * (1 - out_k)
        x = 100 + slide - out_k * 300 * (1 + i * 0.3)
        # numbered box
        box = np.zeros((70, 70, 4), np.float32)
        box[..., :3] = RED
        box[..., 3] = 1
        over(base, box, x + 35, y, a)
        over(base, num, x + 35, y, a)
        over(base, txt, x + 100, y, a, anchor="l")
        if p < 4:
            base[y + 52:y + 56, int(x):int(x) + int(880 * ease_out(p / 4))] += RED
    # clean transition: red wipe band crosses screen, leaves clean frame with lockup
    g = 0.0
    if lf < 3:
        g = [0.5, 0.25, 0.08][lf]
    wipe = (lf - 61) / 9
    if 0 <= wipe <= 1.4:
        cx = -300 + wipe * (W + 900)
        band = np.clip(1 - np.abs(XX + (YY - H / 2) * 0.25 - cx) / 260, 0, 1)
        add_light(base, RED * 1.6, band)
        clean = (XX + (YY - H / 2) * 0.25) < cx - 200
        base[clean] = 0.0
    if lf >= 67:
        base[:] = 0.0 if lf >= 72 else base
        # lockup on clean black
        k = ease_out((lf - 67) / 8)
        fade_out = 1 - ease_io((lf - 82) / 7)
        L = title_layers()
        a = k * fade_out
        over(base, L["uitm"], W / 2, 870, a, 0.42)
        over(base, L["safety"], W / 2, 960, a, 0.42)
        over(base, L["alert"], W / 2, 1052, a, 0.42)
        lw = int(420 * k)
        base[1120:1123, W // 2 - lw // 2:W // 2 + lw // 2] = RED * a
        over(base, text_rgba("SAFETY AUDIT PRESENTATION", F_MONO, 26, (210, 210, 210), 6), W / 2, 1160, a * clamp01((lf - 72) / 5))
        return base, 0.0, True
    return base, g, False


# ------------------------------------------------------------------ frame
def render(f):
    clean = False
    if f < 90:
        base, g = scene_opening(f)
    elif f < 210:
        base, g = scene_title(f)
        if f < 96:  # glitch-in from opening
            g = max(g, 1.0 - (f - 90) / 6)
    elif f < 360:
        base, g = scene_investigation(f)
        if f < 214:
            g = max(g, 1.0 - (f - 210) / 4)
    else:
        base, g, clean = scene_outro(f)
        if f < 363:
            g = max(g, 0.9 - (f - 360) / 3)
    # camera shake on impacts
    shake = 0.0
    for hit, amp in [(6, 14), (28, 10), (90, 18), (210, 14), (255, 9), (285, 9), (315, 11), (360, 10), (375, 8), (390, 8)]:
        if f >= hit:
            shake += amp * math.exp(-(f - hit) / 3.5)
    if shake > 0.5:
        r = np.random.default_rng(f + 77)
        dx, dy = int(r.normal(0, shake)), int(r.normal(0, shake))
        base = np.roll(np.roll(base, dy, 0), dx, 1)
    base = glitch(base, f, g)
    if not clean:
        base = chroma(base, 2)
        base = finish(base, f, 0.03 if f >= 6 else 0.0)
    else:
        grain(base, f, 0.01)
    if f < 6:
        base[:] = 0
    return (np.clip(base, 0, 1) ** (1 / 1.0) * 255).astype(np.uint8).tobytes()


def main():
    audio, out = sys.argv[1], sys.argv[2]
    if len(sys.argv) > 3 and sys.argv[3] == "--preview":
        for f in map(int, sys.argv[4].split(",")):
            Image.frombytes("RGB", (W, H), render(f)).save(f"{out}_{f:03d}.png")
        return
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", audio,
           "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-maxrate", "25M", "-bufsize", "50M", "-pix_fmt", "yuv420p",
           "-profile:v", "high", "-tune", "film", "-movflags", "+faststart",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-shortest", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(4) as pool:
        for i, fr in enumerate(pool.imap(render, range(NF), chunksize=2)):
            p.stdin.write(fr)
            if i % 50 == 0:
                print("frame", i, flush=True)
    p.stdin.close()
    p.wait()
    print("done", out)


if __name__ == "__main__":
    main()
