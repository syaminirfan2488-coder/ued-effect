"""UED 102 cinematic intro: 15 s, 1920x1080, 30 fps (450 frames).

Scene 1 (0-4 s)   two smoke balls drift slowly towards each other
Scene 2 (4-7 s)   collision + energy pulse (flash, shockwave, particles, smoke wave)
Scene 3 (7-10 s)  smoke disperses, UiTM logo materialises as a hologram
Scene 4 (10-13 s) text reveal with scanning / flicker
Scene 5 (13-15 s) hold, then fade to black

Smoke is a 2D incompressible fluid simulation (semi-Lagrangian advection, spectral
pressure projection, vorticity confinement) with flow-advected noise for fine detail.

usage: python3 render.py OUT.mp4 [--preview N]   (preview renders every Nth frame to PNG)
"""
import os, sys, math, subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1920, 1080, 30
NF = 15 * FPS                      # exactly 450 frames
TC = 5.5                           # moment the two balls merge
S = 3                              # sim cell = 3 px
PX, PY = 64, 36                    # sim padding (cells) outside the frame
SW, SH = W // S + 2 * PX, H // S + 2 * PY   # 768 x 432

def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def sm(a, b, x):  # scalar
    return float(smooth(a, b, x))

def spectral_noise(h, w, beta, seed):
    rng = np.random.default_rng(seed)
    ky = np.fft.fftfreq(h)[:, None]; kx = np.fft.rfftfreq(w)[None, :]
    k = np.sqrt(kx ** 2 + ky ** 2); k[0, 0] = 1
    amp = k ** (-beta / 2); amp[0, 0] = 0
    ph = rng.normal(size=(h, w // 2 + 1)) + 1j * rng.normal(size=(h, w // 2 + 1))
    n = np.fft.irfft2(ph * amp, s=(h, w))
    n = (n - n.mean()) / n.std()
    return n.astype(np.float32)

# ---------------------------------------------------------------- layout
LOGO = np.asarray(Image.open(os.path.join(HERE, 'uitm_logo.png')).convert('RGBA')).astype(np.float32) / 255
LW = 900
LH = round(LOGO.shape[0] * LW / LOGO.shape[1])
FONT1 = ImageFont.truetype('/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf', 84)
FONT2 = ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-Medium.otf', 44)
TEXT1, TEXT2 = 'UED 102', 'UITM PERLIS, KAMPUS ARAU'
TRACK1, TRACK2 = 10, 9
GAP_LOGO_TEXT, GAP_TEXT = 72, 40
cap1 = FONT1.getbbox('UED')[3] - FONT1.getbbox('UED')[1]
cap2 = FONT2.getbbox('UITM')[3] - FONT2.getbbox('UITM')[1]
block_h = LH + GAP_LOGO_TEXT + cap1 + GAP_TEXT + cap2
LY0 = (H - block_h) // 2 + 6
LX0 = (W - LW) // 2
T1Y = LY0 + LH + GAP_LOGO_TEXT
T2Y = T1Y + cap1 + GAP_TEXT
CX, CY = W / 2, LY0 + LH / 2          # collision / logo centre

def render_line(text, font, track, top):
    """Render a tracked text line into a full-width strip; returns (alpha, y0, char_index_per_column)."""
    widths = [font.getlength(c) for c in text]
    total = sum(widths) + track * (len(text) - 1)
    pad = 40
    bb = font.getbbox(text)
    h = bb[3] + pad * 2
    img = Image.new('L', (W, h), 0)
    d = ImageDraw.Draw(img)
    x = (W - total) / 2
    cols = np.full(W, -1, np.int32)
    for i, c in enumerate(text):
        d.text((x, pad), c, font=font, fill=255)
        cols[int(x):int(x + widths[i] + track)] = i
        x += widths[i] + track
    a = np.asarray(img).astype(np.float32) / 255
    # crop so cap-top lands on `top`
    capt = font.getbbox(text[0])[1] + pad
    return a, top - capt, cols, (W - total) / 2, total

TXT = [render_line(TEXT1, FONT1, TRACK1, T1Y), render_line(TEXT2, FONT2, TRACK2, T2Y)]

# logo layers in a padded region
LP = 110
RX0, RY0 = LX0 - LP, LY0 - LP
RW, RH = LW + 2 * LP, LH + 2 * LP
lg = cv2.resize(LOGO, (LW, LH), interpolation=cv2.INTER_AREA)
L_rgb = np.zeros((RH, RW, 3), np.float32); L_a = np.zeros((RH, RW), np.float32)
L_rgb[LP:LP + LH, LP:LP + LW] = lg[..., :3]; L_a[LP:LP + LH, LP:LP + LW] = lg[..., 3]
L_lum = (L_rgb @ np.array([0.3, 0.55, 0.15], np.float32))
HOLO_DEEP = np.array([0.10, 0.42, 1.00], np.float32)
HOLO_HI = np.array([0.80, 0.94, 1.00], np.float32)
t_ = np.clip(L_lum, 0, 1)[..., None] ** 0.75
L_holo = HOLO_DEEP * (1 - t_) * 0.95 + HOLO_HI * t_ * 1.15
ga = cv2.GaussianBlur(L_a, (0, 0), 1.2)
gl = cv2.GaussianBlur(L_lum * L_a, (0, 0), 1.0)
edge = np.hypot(cv2.Sobel(ga, cv2.CV_32F, 1, 0), cv2.Sobel(ga, cv2.CV_32F, 0, 1)) + \
       0.5 * np.hypot(cv2.Sobel(gl, cv2.CV_32F, 1, 0), cv2.Sobel(gl, cv2.CV_32F, 0, 1))
L_edge = np.clip(edge / np.percentile(edge[edge > 0.05], 90), 0, 1.5)
L_glow = cv2.GaussianBlur(L_a, (0, 0), 14) * 0.6 + cv2.GaussianBlur(L_a, (0, 0), 40) * 0.5
_rng = np.random.default_rng(7)
blk = cv2.resize(_rng.random((RH // 6 + 1, RW // 6 + 1)).astype(np.float32), None, fx=6, fy=6,
                 interpolation=cv2.INTER_NEAREST)[:RH, :RW]
L_dis = 0.7 * blk + 0.3 * _rng.random((RH, RW)).astype(np.float32)   # digital dissolve order
yy_r = np.arange(RH, dtype=np.float32)[:, None]

# ---------------------------------------------------------------- textures / grids
TEX = spectral_noise(1024, 1024, 2.4, 1)
TEX = (TEX - TEX.min()) / (TEX.max() - TEX.min())
TEX2 = spectral_noise(512, 512, 2.0, 2)
HAZE = spectral_noise(270, 480, 3.2, 3)
YF, XF = np.mgrid[0:H, 0:W].astype(np.float32)
RC = np.hypot(XF - CX, YF - CY)
VIGN = (1 - 0.55 * smooth(0.35, 1.25, np.hypot((XF - W / 2) / (W / 2), (YF - H / 2) / (H / 2) * 0.9)))[..., None]
BG = np.stack([0.010 + 0.000 * XF, 0.014 + 0 * XF, 0.026 + 0 * XF], -1) + \
     np.exp(-(RC / 760) ** 2)[..., None] * np.array([0.020, 0.032, 0.058], np.float32)
BG = BG.astype(np.float32)

# ---------------------------------------------------------------- particles
prng = np.random.default_rng(11)
NB = 1100   # burst particles
B_dir = prng.uniform(0, 2 * np.pi, NB)
B_flat = prng.random(NB) < 0.6               # most fly in a flattened (perspective) disc
B_spd = prng.uniform(250, 1350, NB) * np.where(B_flat, 1.0, 0.55)
B_vx = np.cos(B_dir) * B_spd
B_vy = np.sin(B_dir) * B_spd * np.where(B_flat, 0.30, 0.9)
B_life = prng.uniform(1.0, 3.4, NB)
B_size = prng.uniform(0.4, 1.0, NB)
B_tw = prng.uniform(0, 6.28, NB)
B_delay = prng.uniform(0, 0.12, NB)
NA = 170    # ambient motes
A_x = prng.uniform(0, W, NA); A_y = prng.uniform(0, H, NA)
A_vx = prng.normal(0, 6, NA); A_vy = prng.uniform(-18, -4, NA)
A_z = prng.random(NA)                         # depth: 0 far (small, dim) .. 1 near (bokeh)
A_tw = prng.uniform(0, 6.28, NA); A_tf = prng.uniform(0.3, 1.2, NA)
ND = 260    # digital particles around the hologram
D_x = prng.normal(CX, LW * 0.32, ND); D_y0 = prng.uniform(LY0 - 40, LY0 + LH + 260, ND)
D_vy = prng.uniform(-30, -8, ND); D_ph = prng.uniform(0, 6.28, ND); D_t0 = prng.uniform(7.4, 10.5, ND)
D_sz = prng.integers(1, 3, ND)

def splat(buf, x, y, v):
    ok = (x >= 0) & (x < W - 1) & (y >= 0) & (y < H - 1) & (v > 0)
    x, y, v = x[ok], y[ok], v[ok]
    x0 = x.astype(np.int32); y0 = y.astype(np.int32); fx = x - x0; fy = y - y0
    np.add.at(buf, (y0, x0), v * (1 - fx) * (1 - fy)); np.add.at(buf, (y0, x0 + 1), v * fx * (1 - fy))
    np.add.at(buf, (y0 + 1, x0), v * (1 - fx) * fy); np.add.at(buf, (y0 + 1, x0 + 1), v * fx * fy)

# flicker sequences (deterministic per frame)
frng = np.random.default_rng(23)
FLK = frng.random(NF + 10)
GL_ON = frng.random(NF + 10)
GL_SEED = frng.integers(0, 1 << 30, NF + 10)

# ---------------------------------------------------------------- fluid simulation
class Sim:
    """Two smoke species (A = white orb, B = blue orb) sharing one velocity field."""
    def __init__(self):
        self.u = np.zeros((SH, SW), np.float32); self.v = np.zeros((SH, SW), np.float32)
        self.d = [np.zeros((SH, SW), np.float32), np.zeros((SH, SW), np.float32)]
        self.gy, self.gx = np.mgrid[0:SH, 0:SW].astype(np.float32)
        self.ky = (2 * np.pi * np.fft.fftfreq(SH))[:, None].astype(np.float32)
        self.kx = (2 * np.pi * np.fft.rfftfreq(SW))[None, :].astype(np.float32)
        k2 = self.kx ** 2 + self.ky ** 2; k2[0, 0] = 1; self.k2 = k2
        self.noise = [spectral_noise(SH, SW, 3.0, 40 + i) for i in range(4)]
        self.inj = spectral_noise(SH, SW, 2.2, 50)
        self.edge_n = spectral_noise(SH, SW, 2.6, 51)
        e = np.minimum.reduce([self.gx, SW - 1 - self.gx, self.gy, SH - 1 - self.gy])
        self.sponge = smooth(0, 24, e).astype(np.float32)
        self.c = [np.stack([self.gx, self.gy]).copy(), np.stack([self.gx, self.gy]).copy()]
        self.age = [0, 24]
        self.off = [np.zeros(2, np.float32), np.array([311.0, 177.0], np.float32)]
        self.orng = np.random.default_rng(5)

    def adv(self, f, dt):
        mx = self.gx - dt * self.u; my = self.gy - dt * self.v
        return cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    def project(self, src=None):
        uh = np.fft.rfft2(self.u); vh = np.fft.rfft2(self.v)
        kd = (self.kx * uh + self.ky * vh) / self.k2
        uh -= self.kx * kd; vh -= self.ky * kd
        if src is not None:   # expanding (divergent) potential flow: div u = src
            src = src - src.mean()
            sh = np.fft.rfft2(src) / self.k2
            uh += -1j * self.kx * sh; vh += -1j * self.ky * sh
        self.u = np.fft.irfft2(uh, s=(SH, SW)).astype(np.float32)
        self.v = np.fft.irfft2(vh, s=(SH, SW)).astype(np.float32)

    def curl_noise(self, t, amp):
        sh = int(t * 9) % SW
        n = np.roll(self.noise[0], sh, axis=1) * 0.5 + np.roll(self.noise[1], -sh // 2, axis=0) * 0.5
        dy = np.roll(n, -1, 0) - np.roll(n, 1, 0); dx = np.roll(n, -1, 1) - np.roll(n, 1, 1)
        return dy * amp, -dx * amp

    def step(self, t, dt=0.5):
        u, v = self.u, self.v
        src = np.zeros((SH, SW), np.float32)
        ccx, ccy = CX / S + PX, CY / S + PY
        # ---- orb emitters (follow the reference: two orbs spiralling, then a horizontal collision)
        if t < TC - 0.04:
            for k in range(2):
                px, py = orb_pos(t, k); qx, qy = orb_pos(t + 1 / FPS, k)
                ox, oy = px / S + PX, py / S + PY
                vx, vy = (qx - px) / S, (qy - py) / S
                r2 = ((self.gx - ox) ** 2 + (self.gy - oy) ** 2) / (10.0 ** 2)
                g = np.exp(-r2)
                inj = np.roll(np.roll(self.inj, int(t * 37), 0), int(t * 23), 1)
                rate = 1.6 * sm(-0.4, 0.3, t) * (1 - 0.4 * sm(TC - 1.0, TC, t))
                self.d[k] += rate * dt * g * np.clip(0.75 + 0.5 * inj, 0.1, 2)
                u += (vx * 0.30 - u) * g * 0.35 * dt; v += (vy * 0.30 - v) * g * 0.35 * dt
                src += 0.045 * np.exp(-r2 * 0.5)               # puffing: trail swells as it leaves the orb
        # ---- collision: one round smoke ball, white on the left half, blue on the right
        if TC - 0.06 < t < TC + 0.45:
            ramp = sm(TC - 0.06, TC + 0.05, t) * (1 - sm(TC + 0.3, TC + 0.45, t))
            r2 = ((self.gx - ccx) ** 2 + (self.gy - ccy) ** 2) / (44.0 ** 2)
            g = np.exp(-r2 * 1.3) * ramp * 1.5 * np.clip(0.6 + 0.8 * self.inj, 0.05, 2.5)
            side = smooth(-6, 6, (self.gx - ccx) + 9 * self.edge_n)
            self.d[0] += g * (1 - side) * dt; self.d[1] += g * side * dt
            k = math.exp(-((t - TC - 0.08) / 0.18) ** 2) * 1.0
            src += k * np.exp(-r2 * 0.9)
        # ---- turbulence + vorticity confinement
        turb = 1.0 + 0.4 * sm(TC + 0.3, TC + 1.2, t) - 0.6 * sm(TC - 0.3, TC + 0.2, t) * (1 - sm(TC + 0.5, TC + 1.2, t))
        cu, cv_ = self.curl_noise(t, 0.018 * turb)
        u += cu * dt; v += cv_ * dt
        w = (np.roll(v, -1, 1) - np.roll(v, 1, 1) - np.roll(u, -1, 0) + np.roll(u, 1, 0)) * 0.5
        aw = np.abs(w)
        nx = (np.roll(aw, -1, 1) - np.roll(aw, 1, 1)) * 0.5; ny = (np.roll(aw, -1, 0) - np.roll(aw, 1, 0)) * 0.5
        nl = np.sqrt(nx * nx + ny * ny) + 1e-5
        eps = 0.36
        u += eps * (ny / nl) * w * dt; v += -eps * (nx / nl) * w * dt
        self.u, self.v = u, v
        self.project(src)
        # ---- advection
        self.u, self.v = self.adv(self.u, dt), self.adv(self.v, dt)
        for k in range(2):
            self.d[k] = self.adv(self.d[k], dt)
        for i in range(2):
            self.c[i] = np.stack([self.adv(self.c[i][0], dt), self.adv(self.c[i][1], dt)])
        # ---- dissipation: trails fade slowly before the collision, the ball dissolves from 7 s
        decay = 0.95 + 0.049 * sm(TC - 0.2, TC + 0.4, t) - 0.035 * sm(7.2, 9.6, t) + 0.028 * sm(10.5, 12, t)
        for k in range(2):
            self.d[k] = np.minimum(self.d[k] * decay ** dt, 2.2) * self.sponge
        vd = 0.997 - 0.05 * sm(TC + 0.5, TC + 1.2, t) * (1 - sm(TC + 1.6, 7.2, t)) - 0.004 * sm(9, 11, t)
        self.u *= self.sponge * vd ** dt; self.v *= self.sponge * vd ** dt

    def frame(self, t):
        self.step(t); self.step(t + 0.5 / FPS)
        P = 48
        ws = []
        for i in range(2):
            self.age[i] += 1
            if self.age[i] >= P:
                self.age[i] = 0
                self.c[i] = np.stack([self.gx, self.gy]).copy()
                self.off[i] = self.orng.uniform(0, 1024, 2).astype(np.float32)
            ws.append(1 - abs(2 * self.age[i] / P - 1))
        s = ws[0] + ws[1]
        crop = lambda a: a[PY:PY + H // S, PX:PX + W // S].copy()
        return dict(d=[crop(self.d[0]), crop(self.d[1])],
                    c=[(self.c[i][:, PY:PY + H // S, PX:PX + W // S] - np.array([PX, PY], np.float32)[:, None, None]).astype(np.float32)
                       for i in range(2)],
                    off=[o.copy() for o in self.off], w=[ws[0] / s, ws[1] / s])

def orb_pos(t, k):
    """Orb centre in pixels. k=0 white (starts top, ends left), k=1 blue (starts bottom, ends right)."""
    u = min(max(t / TC, 0.0), 1.0)
    th = -math.pi / 2 - 2.5 * math.pi * (1 - (1 - u) ** 2.2) + (math.pi if k else 0)
    r = 400 * (1 - u ** 1.7)
    wob = 1 + 0.13 * math.sin(t * 2.3 + k * 2.4) + 0.05 * math.sin(t * 5.1 + k)
    sq = 0.58 + 0.12 * math.sin(t * 1.3 + k * 1.7)
    return CX + r * math.cos(th) * wob, CY + r * math.sin(th) * sq * wob - 40 * (1 - u) * math.sin(t * 1.1 + k * 3)

# ---------------------------------------------------------------- per-frame rendering
SMOKE_COL = [np.array([0.85, 0.93, 1.00], np.float32), np.array([0.12, 0.42, 1.00], np.float32)]
ORB_COL = [np.array([0.85, 0.92, 1.00], np.float32), np.array([0.20, 0.50, 1.00], np.float32)]
REVEAL_N = cv2.resize(spectral_noise(270, 480, 2.4, 61), (W, H), interpolation=cv2.INTER_CUBIC)

def orb_light(t):
    """Per-orb intensity (pre-collision) and their pixel positions."""
    if t >= TC:
        return []
    I = sm(-0.2, 0.6, t) * (0.8 + 0.9 * sm(TC - 2.0, TC, t) ** 2)
    return [(orb_pos(t, k), I, k) for k in range(2)]

def smoke_layer(st, t):
    det = 0
    for i in range(2):
        cx = cv2.resize(st['c'][i][0], (W, H), interpolation=cv2.INTER_LINEAR) * S * 0.75 + st['off'][i][0]
        cy = cv2.resize(st['c'][i][1], (W, H), interpolation=cv2.INTER_LINEAR) * S * 0.75 + st['off'][i][1]
        a = cv2.remap(TEX, cx, cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        b = cv2.remap(TEX2, cx * 1.9, cy * 1.9, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        det = det + st['w'][i] * (a + 0.08 * b)
    mod = np.exp(2.6 * (det - 0.55))
    # dissolve of the smoke ball, from the centre outward, with a ragged edge (7.2 s -> 9.8 s)
    rv = sm(7.1, 9.8, t)
    if rv > 0:
        rn = RC / 420 + 0.35 * REVEAL_N - 0.25 * det
        keep = smooth(rv * 2.0 - 0.45, rv * 2.0 - 0.1, rn)
        keep = keep * (1 - 0.8 * sm(9.0, 11, t)) + 0.0
    else:
        keep = 1.0
    alphas, Ds = [], []
    for k in range(2):
        D = np.clip(cv2.resize(st['d'][k], (W, H), interpolation=cv2.INTER_CUBIC), 0, None) * mod
        Ds.append(D)
        alphas.append((1 - np.exp(-1.7 * D)) * keep)
    dsum = st['d'][0] + st['d'][1]
    acc = np.zeros_like(dsum)
    for k in range(1, 7):
        acc += np.roll(np.roll(dsum, 2 * k, 1), 2 * k, 0) * 0.5
    Tl = cv2.resize(np.exp(-0.30 * acc), (W, H), interpolation=cv2.INTER_LINEAR)
    hd = cv2.resize(Ds[0] + Ds[1], (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    hd = cv2.GaussianBlur(hd, (0, 0), 1.5)
    gx = cv2.Sobel(hd, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(hd, cv2.CV_32F, 0, 1, ksize=3)
    sh = np.clip(0.55 + 0.9 * (gx * 0.6 + gy * 0.8) / (np.abs(hd) + 0.6), 0, 1.2)
    sh = cv2.resize(sh, (W, H), interpolation=cv2.INTER_LINEAR)
    shade = (0.30 + 0.70 * Tl * (0.45 + 0.55 * sh))[..., None]
    # light from the orbs, the collision energy and (later) the hologram
    lit = np.zeros((H, W, 3), np.float32)
    for (ox, oy), I, k in orb_light(t):
        dd = np.hypot(XF - ox, YF - oy)
        lit += (np.exp(-dd / 180) * 1.6 + np.exp(-dd / 520) * 0.35)[..., None] * ORB_COL[k] * I
    E = energy(t)
    lit += (np.exp(-RC / 300) * 3.0 * E)[..., None] * np.array([0.6, 0.8, 1.0], np.float32)
    lit += (np.exp(-(RC / 330) ** 1.5) * 1.1 * sm(TC - 0.05, TC + 0.25, t) * (1 - sm(7.2, 9.4, t)))[..., None] * np.array([0.7, 0.85, 1.0], np.float32)
    lit += (np.exp(-RC / 520) * 0.45 * sm(7.4, 9.0, t))[..., None] * np.array([0.25, 0.5, 1.0], np.float32)
    col = np.zeros((H, W, 3), np.float32); asum = np.zeros((H, W), np.float32)
    for k in range(2):
        a = alphas[k]
        thin = (a * (1 - a) * 2.5)[..., None]
        c = SMOKE_COL[k] * shade * (0.85 if k == 0 else 1.05) + lit * (0.35 + thin) * (SMOKE_COL[k] * 0.6 + 0.4)
        col += c * a[..., None]; asum += a
    alpha = 1 - (1 - alphas[0]) * (1 - alphas[1])
    col = col / np.maximum(asum, 1e-4)[..., None]
    return col.astype(np.float32), alpha.astype(np.float32)

def energy(t):
    """Light level at the collision centre."""
    if t < TC:
        return 0.0
    x = t - TC
    return (1 - math.exp(-x / 0.03)) * (0.95 * math.exp(-x / 0.32) + 0.12 * math.exp(-x / 1.6))

def holo_flicker(i, amp):
    f = FLK[i]
    v = 1 - amp * (0.5 * f + (0.9 if f > 0.93 else 0))
    return v

def glitch_shift(img, seed, strength):
    r = np.random.default_rng(seed)
    out = img.copy()
    h = img.shape[0]
    for _ in range(r.integers(2, 6)):
        y0 = r.integers(0, h - 8); hh = r.integers(3, 26)
        out[y0:y0 + hh] = np.roll(img[y0:y0 + hh], int(r.integers(-1, 2) * r.uniform(4, 22) * strength), axis=1)
    return out

def render(args):
    i, st = args
    t = i / FPS
    # ---------------- background (scene-linear)
    hz = cv2.resize(np.roll(HAZE, int(t * 4), 1), (W, H), interpolation=cv2.INTER_CUBIC)
    img = BG * (1 + 0.18 * hz[..., None])
    col, alpha = smoke_layer(st, t)
    a3 = alpha[..., None]
    img = img * (1 - a3) + col * a3
    # ---------------- glowing orb heads (bright core, coloured halo, small streak)
    for (ox, oy), I, k in orb_light(t):
        dd2 = (XF - ox) ** 2 + (YF - oy) ** 2
        core = np.exp(-dd2 / (2 * 16.0 ** 2)) * 3.0 + np.exp(-dd2 / (2 * 55.0 ** 2)) * 0.9 + np.exp(-np.sqrt(dd2) / 260) * 0.30
        img = img + (core * I)[..., None] * (ORB_COL[k] * 0.7 + 0.3)
        st_ = np.exp(-((YF - oy) / 2.5) ** 2) * np.exp(-((XF - ox) / 260) ** 2) * 0.35 * I * sm(1.5, TC, t)
        img = img + st_[..., None] * ORB_COL[k]
    # ---------------- collision light: core, halo, anamorphic streak, shockwave
    E = energy(t)
    if E > 0.002:
        core = np.exp(-(RC / 55) ** 2) * 2.6 + np.exp(-(RC / 210) ** 2) * 0.55 + np.exp(-RC / 520) * 0.18
        img = img + (core * E)[..., None] * np.array([0.75, 0.88, 1.0], np.float32)
        streak = np.exp(-((YF - CY) / 3.2) ** 2) * np.exp(-((XF - CX) / 620) ** 2) + \
                 0.35 * np.exp(-((YF - CY) / 14) ** 2) * np.exp(-((XF - CX) / 900) ** 2)
        img = img + (streak * E * 1.1)[..., None] * np.array([0.35, 0.62, 1.0], np.float32)
    x = t - TC
    if 0 < x < 2.2:
        for (spd, ratio, thick, inten, dl) in ((1250, 0.32, 10, 1.0, 0.0), (900, 0.95, 26, 0.35, 0.06)):
            xx = max(x - dl, 0)
            rad = spd * (1 - math.exp(-xx / 0.55)) * 0.62 + 1
            th = thick * (1 + 2.5 * xx)
            fade = math.exp(-xx / 0.55) * sm(0, 0.05, xx)
            if fade < 0.01:
                continue
            re = np.hypot(XF - CX, (YF - CY) / ratio)
            ring = np.exp(-((re - rad) / th) ** 2) * fade * inten
            img = img + ring[..., None] * np.array([0.40, 0.70, 1.0], np.float32) * 0.9
    # ---------------- particles (burst + ambient motes)
    pb = np.zeros((H, W), np.float32); pbk = np.zeros((H, W), np.float32)
    if 0 < x < 3.6:
        xa = np.clip(x - B_delay, 0, None)
        tau = 0.55
        travel = tau * (1 - np.exp(-xa / tau))
        life = np.clip(1 - xa / B_life, 0, 1)
        bright = life ** 1.5 * (0.6 + 0.4 * np.sin(B_tw + t * 22)) * B_size * (xa > 0)
        vfac = np.exp(-xa / tau)
        for s in np.linspace(0, 1, 5):   # motion streaks
            tr = travel - s * vfac / FPS * 1.4
            splat(pb, CX + B_vx * tr, CY + B_vy * tr + 30 * xa ** 2, bright * 0.55)
    ax = (A_x + A_vx * t) % W; ay = (A_y + A_vy * t) % H
    ab = (0.25 + 0.35 * np.sin(A_tw + t * A_tf * 2.5) ** 2) * sm(0, 1.5, t)
    near = A_z > 0.82
    splat(pb, ax[~near], ay[~near], ab[~near] * (0.35 + 0.6 * A_z[~near]))
    splat(pbk, ax[near], ay[near], ab[near] * 1.3)
    # digital particles around the hologram
    dt_ = t - D_t0
    on = dt_ > 0
    if on.any():
        dl = np.clip(1 - dt_ / 4.5, 0, 1) * smooth(0, 0.4, dt_)
        dy = D_y0 + D_vy * dt_
        dv = dl * (0.5 + 0.5 * (np.sin(D_ph + t * 9) > 0.2)) * on * 0.9
        splat(pb, D_x + 6 * np.sin(D_ph + t), dy, dv)
    glowp = cv2.GaussianBlur(pb, (0, 0), 1.2) * 2.2 + cv2.GaussianBlur(pb, (0, 0), 6) * 6 + cv2.GaussianBlur(pbk, (0, 0), 9) * 60
    img = img + glowp[..., None] * np.array([0.62, 0.82, 1.0], np.float32)
    # ---------------- tone map + grade (scene -> display)
    img = 1 - np.exp(-img * 1.15)
    img = img ** np.array([1.04, 1.0, 0.95], np.float32)            # cool shadows, consistent grade
    # ---------------- hologram logo
    if t > 7.2:
        reg = img[RY0:RY0 + RH, RX0:RX0 + RW]
        p_scan = sm(7.3, 8.9, t)
        ys = -30 + p_scan * (RH + 60)
        scan_m = smooth(ys + 6, ys - 18, yy_r)                       # rows above scan line visible
        build = sm(7.6, 9.4, t)
        fill_m = np.clip((build * 1.25 - L_dis) * 6, 0, 1) * scan_m
        true_mix = sm(8.9, 10.2, t) * 0.9
        settle = sm(9.6, 10.6, t)
        flick = holo_flicker(i, 0.40 * (1 - settle) + 0.05)
        sl_amp = 0.28 * (1 - settle) + 0.07
        scanl = 1 - sl_amp * (0.5 + 0.5 * np.sin((yy_r + t * 45) * (2 * np.pi / 4.0)))
        band = np.exp(-((yy_r - ys) / 2.2) ** 2) * (1 - sm(8.6, 9.0, t))
        L = L_holo * (1 - true_mix) + L_rgb * true_mix
        a = (L_a * fill_m * scanl * flick)[..., None]
        if 7.4 < t < 9.8 and GL_ON[i] > 0.62:
            s = GL_SEED[i]
            L = glitch_shift(L, s, 1.0); a = glitch_shift(a, s, 1.0)
        holo_alpha = 0.88 + 0.12 * true_mix
        out = reg * (1 - a * holo_alpha) + L * a * holo_alpha
        # chromatic fringe during materialisation
        cf = (1 - settle) * 0.35
        if cf > 0.01:
            al = (L_a * fill_m)
            out[..., 0] += np.roll(al, -3, 1) * cf * 0.25 * flick
            out[..., 2] += np.roll(al, 3, 1) * cf * 0.45 * flick
        # glowing edges + bloom + scan band
        eg = L_edge * np.maximum(scan_m, 0) * (0.55 * (1 - settle) + 0.22) * flick
        out += (cv2.GaussianBlur(eg, (0, 0), 1.0) + cv2.GaussianBlur(eg, (0, 0), 5) * 0.8)[..., None] * \
            np.array([0.45, 0.75, 1.0], np.float32)
        out += (L_glow * scan_m * (0.22 * (1 - settle) + 0.14) * flick)[..., None] * np.array([0.15, 0.40, 1.0], np.float32)
        out += (band * 0.9)[..., None] * np.array([0.55, 0.85, 1.0], np.float32) * \
            smooth(0, 60, np.minimum(np.arange(RW), RW - 1 - np.arange(RW)))[None, :, None]
        img[RY0:RY0 + RH, RX0:RX0 + RW] = out
        # residual smoke drifting in front of the logo for depth
        fw = 0.85 * (1 - sm(8.6, 10.0, t))
        if fw > 0.01:
            col_d = 1 - np.exp(-col * 1.15)
            af = (alpha * fw)[..., None]
            img = img * (1 - af) + col_d * af
    # ---------------- text reveal
    if t > 9.9:
        for li, (ta, ty, cols, tx0, tw) in enumerate(TXT):
            t0 = 10.0 + li * 0.75
            dur = 1.6 + li * 0.35
            hh = ta.shape[0]
            ys0, ys1 = max(ty, 0), min(ty + hh, H)
            ta = ta[ys0 - ty:ys1 - ty]
            sweep = tx0 - 40 + sm(t0, t0 + dur, t) * (tw + 80)
            xs = np.arange(W, dtype=np.float32)
            cidx = np.maximum(cols, 0)
            # per-character appearance: after the sweep passes, flicker in then hold
            n = len((TEXT1, TEXT2)[li])
            ci = np.arange(n)
            crng = np.random.default_rng(100 + li)
            jit = crng.uniform(0, 0.25, n)
            ctime = t0 + (ci + 0.5) / n * dur + jit
            age = t - ctime
            on = np.random.default_rng(i * 31 + li).random(n) < np.clip(age / 0.45, 0, 1) ** 0.7
            cf = np.where(age < 0, 0, np.where(age > 0.45, 1.0, on * (0.55 + 0.45 * age / 0.45)))
            colvis = np.where(cols >= 0, cf[cidx], 0).astype(np.float32)
            settle = sm(t0 + dur + 0.3, t0 + dur + 1.0, t)
            flick = holo_flicker(i + 7 * li, 0.30 * (1 - settle) + 0.04)
            scanl = 1 - (0.25 * (1 - settle) + 0.06) * (0.5 + 0.5 * np.sin((np.arange(ys0, ys1)[:, None] + t * 45) * (2 * np.pi / 4.0)))
            av = ta * colvis[None, :] * scanl * flick
            white = np.array([0.93, 0.96, 1.0], np.float32)
            holo = np.array([0.55, 0.82, 1.0], np.float32)
            tc = holo * (1 - settle) + white * settle
            reg = img[ys0:ys1]
            reg = reg * (1 - av[..., None]) + tc * av[..., None]
            gl = cv2.GaussianBlur(av, (0, 0), 3) * 0.5 + cv2.GaussianBlur(av, (0, 0), 12) * 0.55
            reg = reg + gl[..., None] * np.array([0.20, 0.50, 1.0], np.float32)
            # vertical scanning bar
            if sm(t0, t0 + dur, t) < 1 and t > t0:
                bar = np.exp(-((xs - sweep) / 3) ** 2) * 0.9 + np.exp(-((xs - sweep) / 25) ** 2) * 0.25
                vm = smooth(0, 30, np.arange(ys1 - ys0)) * smooth(0, 30, np.arange(ys1 - ys0)[::-1])
                reg = reg + (bar[None, :] * vm[:, None])[..., None] * np.array([0.45, 0.78, 1.0], np.float32)
            img[ys0:ys1] = reg
    # ---------------- final grade: vignette, grain, fades
    img = img * VIGN
    g = np.random.default_rng(1000 + i).normal(0, 1, (H // 2, W // 2)).astype(np.float32)
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    img = img + g[..., None] * 0.011
    fade = sm(0, 0.9, t) * (1 - sm(13.6, 14.95, t))
    img = np.clip(img * fade, 0, 1)
    return (img * 255 + 0.5).astype(np.uint8)

def sim_states():
    sim = Sim()
    for k in range(-45, 0):           # pre-roll so the balls are already formed at frame 0
        sim.frame(k / FPS)
    for i in range(NF):
        yield i, sim.frame(i / FPS)

def main():
    out = sys.argv[1]
    prev = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == '--preview' else 0
    import multiprocessing as mp
    ctx = mp.get_context('fork')
    if prev:
        os.makedirs(out, exist_ok=True)
        it = ((i, s) for i, s in sim_states() if i % prev == 0)
        with ctx.Pool(4) as pool:
            for (i, _), fr in zip(((i, None) for i in range(0, NF, prev)), pool.imap(render, it)):
                Image.fromarray(fr).save(os.path.join(out, f'f{i:03d}.jpg'), quality=90)
        return
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                           '-r', str(FPS), '-i', '-', '-frames:v', str(NF), '-c:v', 'libx264', '-preset', 'slow',
                           '-crf', '14', '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709',
                           '-color_trc', 'bt709', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    with ctx.Pool(4) as pool:
        for k, fr in enumerate(pool.imap(render, sim_states(), chunksize=1)):
            ff.stdin.write(fr.tobytes())
            if k % 30 == 0:
                print('frame', k, flush=True)
    ff.stdin.close(); ff.wait()

if __name__ == '__main__':
    main()
