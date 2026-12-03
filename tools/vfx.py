"""Colour-safe VFX compositor.

Works directly on decoded yuv420p planes (no RGB round-trip):
  * frames without effects pass through bit-identical (before encoding)
  * smoke/dust is neutral grey (U=V=128) alpha-composited over the plate
  * camera shake is a pure geometric warp (no value changes)

usage: vfx.py CLIP_NUMBER   (config in CONFIG below)
"""
import sys, json, math, subprocess
import numpy as np, cv2

SCR = '/tmp/claude-0/-home-user-ued-effect/39894a06-2d58-5baf-b8e5-ccd361b6db28/scratchpad'
SRC = '/home/user/ued-effect/source'
OUT = '/home/user/ued-effect/Edited_Clips'
FPS = 60.0

sys.path.insert(0, SCR + "/scripts")
from config import CONFIG

# ---------------------------------------------------------------- utilities
def probe(path):
    o = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,color_space,color_primaries,color_transfer,color_range', '-of', 'json', path]))
    return o['streams'][0]

def fbm_sprite(size, rng, octaves=4):
    """Soft billowy smoke puff: low-frequency fractal noise x lumpy radial falloff, 0..1."""
    acc = np.zeros((size, size), np.float32); amp = 1.0; tot = 0
    for o in range(octaves):
        n = rng.random((size, size)).astype(np.float32)
        s = size / (2 ** o) / 2.2
        n = cv2.GaussianBlur(n, (0, 0), max(s / 2.5, 1.0))
        n = (n - n.mean()) / (n.std() + 1e-6)
        acc += amp * n; tot += amp; amp *= 0.5
    acc /= tot
    yy, xx = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    # lumpy silhouette: a few overlapping blobs
    fall = np.zeros_like(xx, np.float32)
    for _ in range(4):
        cx, cy = rng.normal(0, 0.18, 2); rr = rng.uniform(0.45, 0.7)
        fall = np.maximum(fall, np.clip(1 - np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / rr, 0, 1))
    fall = fall.astype(np.float32) ** 1.3
    d = np.clip(0.6 + 0.4 * acc, 0, None) * fall
    d = cv2.GaussianBlur(d, (0, 0), size / 40)
    return d / d.max()

def person_masks(seg_model, Y, U, V, scale):
    """Return float mask (half-res) of all people, feathered. Model input only - output untouched."""
    h, w = Y.shape
    yuv = np.concatenate([Y.reshape(-1), U.reshape(-1), V.reshape(-1)]).reshape(h * 3 // 2, w)
    bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
    r = seg_model.predict(bgr, imgsz=1280, classes=[0], conf=0.25, verbose=False, retina_masks=True)[0]
    hw = (h // 2, w // 2)
    m = np.zeros(hw, np.float32)
    if r.masks is not None:
        full = r.masks.data.cpu().numpy().max(axis=0).astype(np.float32)        # full-res, tight to body
        m = cv2.resize(full, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
    # slight erosion so dust can meet the silhouette without a dark gap, then soft 1px feather
    m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=1)
    m = cv2.GaussianBlur(m, (0, 0), 0.8)
    return m

class CamTracker:
    """Estimates frame-to-frame camera motion so particles stay locked to the ground."""
    def __init__(self):
        self.prev = None
    def step(self, Y, exclude_boxes):
        g = cv2.resize(Y, (Y.shape[1] // 4, Y.shape[0] // 4), interpolation=cv2.INTER_AREA)
        M = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
        if self.prev is not None:
            mask = np.full(g.shape, 255, np.uint8)
            for b in exclude_boxes:
                x0, y0, x1, y1 = [int(v / 4) for v in b]
                mask[max(y0 - 4, 0):y1 + 4, max(x0 - 4, 0):x1 + 4] = 0
            pts = cv2.goodFeaturesToTrack(self.prev, 300, 0.01, 8, mask=mask)
            if pts is not None and len(pts) > 12:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, pts, None)
                ok = st.ravel() == 1
                if ok.sum() > 10:
                    A, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=1.0)
                    if A is not None:
                        A[:, 2] *= 4
                        M = A
        self.prev = g
        return M

# ---------------------------------------------------------------- particles
class Particles:
    def __init__(self, rng, sprites):
        self.rng = rng; self.sprites = sprites
        self.P = []   # dicts
    def emit(self, x, y, vx, vy, r0, r1, life, a, flat=1.0, lum=215, drag=2.0, delay=0.0):
        self.P.append(dict(x=x, y=y, vx=vx, vy=vy, r0=r0, r1=r1, life=life, age=-delay, a=a, flat=flat,
                           lum=lum, drag=drag, spr=self.rng.integers(len(self.sprites)),
                           ph=self.rng.random() * 6.28, rot=self.rng.random() * 360, spin=self.rng.normal(0, 25)))
    def step(self, dt, M):
        keep = []
        for p in self.P:
            # camera motion
            x, y = p['x'], p['y']
            p['x'] = M[0, 0] * x + M[0, 1] * y + M[0, 2]
            p['y'] = M[1, 0] * x + M[1, 1] * y + M[1, 2]
            p['age'] += dt
            if p['age'] < 0: keep.append(p); continue
            if p['age'] > p['life']: continue
            d = math.exp(-p['drag'] * dt)
            p['vx'] *= d; p['vy'] *= d
            p['vy'] -= 6 * dt * p['r0'] / 10     # gentle buoyancy
            turb = math.sin(p['ph'] + p['age'] * 3.1) * p['r0'] * 0.8
            p['x'] += (p['vx'] + turb) * dt
            p['y'] += p['vy'] * dt
            p['rot'] += p['spin'] * dt
            keep.append(p)
        self.P = keep
    def render(self, hw):
        """Render into half-res density & luminance buffers."""
        H, W = hw
        D = np.zeros((H, W), np.float32); L = np.zeros((H, W), np.float32)
        for p in self.P:
            if p['age'] < 0: continue
            u = p['age'] / p['life']
            r = (p['r0'] + (p['r1'] - p['r0']) * (1 - (1 - u) ** 2)) / 2   # half res
            fade = min(1.0, p['age'] / 0.08) * (1 - u) ** 1.5
            a = p['a'] * fade
            if a < 0.004 or r < 1: continue
            spr = self.sprites[p['spr']]
            sw, sh = max(int(2 * r), 3), max(int(2 * r * p['flat']), 3)
            S = cv2.resize(spr, (sw, sh), interpolation=cv2.INTER_LINEAR)
            if abs(p['flat'] - 1) < 0.2:
                R = cv2.getRotationMatrix2D((sw / 2, sh / 2), p['rot'], 1.0)
                S = cv2.warpAffine(S, R, (sw, sh))
            cx, cy = p['x'] / 2, p['y'] / 2
            x0, y0 = int(cx - sw / 2), int(cy - sh / 2)
            xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + sw, W), min(y0 + sh, H)
            if xa >= xb or ya >= yb: continue
            s = S[ya - y0:yb - y0, xa - x0:xb - x0] * a
            D[ya:yb, xa:xb] += s
            L[ya:yb, xa:xb] += s * p['lum']
        return D, L

def composite(Yf, Uf, Vf, D, L, mask, cfg, rng):
    """Alpha-composite neutral grey smoke (half-res density D) over float planes.
    Smoke luminance is derived from the local background so it reads as lit haze in any scene;
    chroma is blended toward neutral 128 only where smoke exists (no global change)."""
    h, w = Yf.shape
    dev = L / np.maximum(D, 1e-6) - 205.0                      # per-particle brightness variation
    a = np.clip(1 - np.exp(-D * cfg.get('density', 3.2)), 0, cfg.get('max_alpha', 0.7)) * (1 - mask)
    small = cv2.resize(Yf, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.GaussianBlur(small, (0, 0), 6), (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
    lift = cfg.get('lift', 0.62)
    sY = np.clip(bg + (235 - bg) * lift + dev * 0.7, 40, 235)
    a_full = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
    s_full = cv2.resize(sY, (w, h), interpolation=cv2.INTER_LINEAR)
    s_full += rng.normal(0, 1.2, s_full.shape).astype(np.float32)   # grain to match plate noise
    Yf = Yf * (1 - a_full) + s_full * a_full
    Uf = Uf * (1 - a) + 128 * a
    Vf = Vf * (1 - a) + 128 * a
    return Yf, Uf, Vf

# ---------------------------------------------------------------- shake
def shake_track(nframes, events, rng):
    """Per-frame (dx, dy, rot_deg, zoom). Decaying multi-sine shake starting on landing frame."""
    dx = np.zeros(nframes); dy = np.zeros(nframes); rot = np.zeros(nframes); env_cov = np.zeros(nframes)
    for e in events:
        f0 = e['frame']; A = e['amp']; dur = e['dur']; n = int(dur * FPS)
        fr = rng.uniform(13, 18, 3)
        ph = rng.uniform(0, 6.28, 3)
        for k in range(n):
            f = f0 + k
            if f >= nframes: break
            t = k / FPS
            env = math.exp(-t / (dur * 0.32)) * (1 - (k / n) ** 3)
            # first frame: downward jolt (camera reacts to impact)
            vy = math.cos(2 * math.pi * fr[0] * t)
            vx = 0.8 * math.sin(2 * math.pi * fr[1] * t + ph[1]) * 0.5 + 0.2 * math.sin(2 * math.pi * 31 * t + ph[2])
            vr = math.sin(2 * math.pi * fr[2] * t + ph[0])
            dy[f] += A * env * vy
            dx[f] += A * 0.45 * env * vx
            rot[f] += e.get('rot', 0.18) * env * vr
            env_cov[f] = max(env_cov[f], env * (A * 1.1 + e.get('rot', 0.18) * math.pi / 180 * 1100))
    return dx, dy, rot, env_cov

def warp_plane(P, dx, dy, rot, zoom, scale, interp=cv2.INTER_CUBIC):
    h, w = P.shape
    R = cv2.getRotationMatrix2D((w / 2, h / 2), rot, zoom)
    R[0, 2] += dx * scale; R[1, 2] += dy * scale
    return cv2.warpAffine(P, R, (w, h), flags=interp, borderMode=cv2.BORDER_REFLECT)

# ---------------------------------------------------------------- main
def main(clip):
    cfg = CONFIG[clip]
    src = f'{SRC}/{clip}.mp4'
    info = probe(src)
    w, h = info['width'], info['height']
    pose = json.load(open(f'{SCR}/pose/{clip}.json'))
    n = len(pose)
    rng = np.random.default_rng(cfg.get('seed', int(clip) * 7919))
    sprites = [fbm_sprite(128, rng) for _ in range(10)]
    parts = Particles(rng, sprites)

    # ---- events
    lands = [dict(e) for e in cfg.get('land', [])]
    for e in lands:
        e['frame'] = int(round(e['t'] * FPS))
    sdx, sdy, srot, scov = shake_track(n + 5, lands, rng)
    runs = cfg.get('run', [])

    def person(f, pid):
        if f >= n: return None
        for p in pose[f]:
            if p['id'] in (pid if isinstance(pid, (list, tuple)) else [pid]): return p
        return None

    seg = None
    if lands or runs:
        from ultralytics import YOLO
        seg = YOLO(f'{SCR}/models/yolo11m-seg.pt')

    # ---- I/O
    dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', src, '-f', 'rawvideo', '-pix_fmt', 'yuv420p',
                            '-fps_mode', 'passthrough', '-'], stdout=subprocess.PIPE)
    tags = []
    if info.get('color_space') == 'bt709':
        tags = ['-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{w}x{h}',
                            '-framerate', '60', '-i', '-', '-i', src, '-map', '0:v', '-map', '1:a?', '-c:a', 'copy',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-profile:v', 'high',
                            '-pix_fmt', 'yuv420p', *tags, '-movflags', '+faststart',
                            f'{SCR}/render_tmp_{clip}.mp4'], stdin=subprocess.PIPE)
    fsz = w * h * 3 // 2
    cam = CamTracker()
    prev_foot = {}
    f = 0
    touched = 0
    while True:
        buf = dec.stdout.read(fsz)
        if len(buf) < fsz: break
        fr = np.frombuffer(buf, np.uint8)
        Y = fr[:w * h].reshape(h, w); U = fr[w * h:w * h + w * h // 4].reshape(h // 2, w // 2)
        V = fr[w * h + w * h // 4:].reshape(h // 2, w // 2)
        boxes = [p['box'] for p in pose[f]] if f < n else []
        t = f / FPS

        # --- emit landing dust
        for e in lands:
            if f == e['frame'] and e.get('dust', True):
                p = person(f, e['id'])
                if p:
                    b = p['box']; ph = b[3] - b[1]
                    k = p['kp']
                    feet = [(k[i][0], k[i][1]) for i in (15, 16) if k[i][2] > 0.3] or [((b[0] + b[2]) / 2, b[3])]
                    gy = max(b[3], max(fy for _, fy in feet) + ph * 0.03)
                    s = e.get('dust_scale', 1.0)
                    for _ in range(int(22 * s) + 8):
                        fx = feet[rng.integers(len(feet))][0] + rng.normal(0, ph * 0.04)
                        side = rng.choice([-1, 1])
                        sp = rng.uniform(0.8, 2.6) * ph * s
                        parts.emit(fx, gy - rng.uniform(0, ph * 0.03), side * sp, -rng.uniform(0.1, 0.5) * ph * s,
                                   r0=ph * 0.08 * s, r1=ph * rng.uniform(0.3, 0.55) * s, life=rng.uniform(0.7, 1.3),
                                   a=rng.uniform(0.16, 0.28) * e.get('dust_alpha', 1.0), flat=rng.uniform(0.55, 0.8),
                                   lum=cfg.get('lum', 205) + rng.uniform(-12, 10), drag=3.6,
                                   delay=rng.uniform(0, 0.05))

        # --- emit running trail
        for rcfg in runs:
            if rcfg['t0'] <= t <= rcfg['t1']:
                p = person(f, rcfg['id'])
                if p:
                    b = p['box']; ph = b[3] - b[1]; k = p['kp']
                    key = (id(rcfg))
                    cx = (b[0] + b[2]) / 2
                    vx_run = (cx - prev_foot.get(key, cx)) * FPS
                    prev_foot[key] = cx
                    direction = np.sign(vx_run) if abs(vx_run) > 5 else rcfg.get('dir', 1)
                    ramp = min(1, (t - rcfg['t0']) / 0.25, (rcfg['t1'] - t) / 0.25 + 0.0)
                    ramp = max(ramp, 0)
                    feet = [(k[i][0], k[i][1]) for i in (15, 16) if k[i][2] > 0.3]
                    if not feet: feet = [(cx, b[3])]
                    # contact foot = lowest one in image
                    fx, fy = max(feet, key=lambda q: q[1])
                    gy = max(fy + ph * 0.035, b[3] - ph * 0.01)
                    rate = rcfg.get('rate', 3.0) * ramp
                    nem = int(rate) + (1 if rng.random() < rate - int(rate) else 0)
                    s = rcfg.get('scale', 1.0)
                    for _ in range(nem):
                        ex = fx - direction * ph * rng.uniform(0.02, 0.08)
                        parts.emit(ex + rng.normal(0, ph * 0.02), gy - rng.uniform(0, ph * 0.04),
                                   -direction * (rng.uniform(0.03, 0.18) * abs(vx_run) + rng.uniform(0.05, 0.2) * ph) + rng.normal(0, ph * 0.06),
                                   -rng.uniform(0.1, 0.3) * ph,
                                   r0=ph * 0.08 * s, r1=ph * rng.uniform(0.3, 0.5) * s,
                                   life=rng.uniform(0.9, 1.5), a=rng.uniform(0.12, 0.22) * rcfg.get('alpha', 1.0),
                                   flat=rng.uniform(0.75, 1.0), lum=cfg.get('lum', 205) + rng.uniform(-14, 12),
                                   drag=1.6)
                    # low ground-hugging dust kicked from the contact foot
                    if rng.random() < 0.6 * ramp:
                        parts.emit(fx, gy, -direction * rng.uniform(0.2, 0.6) * ph, -rng.uniform(0, 0.05) * ph,
                                   r0=ph * 0.03 * s, r1=ph * 0.14 * s, life=rng.uniform(0.5, 0.8),
                                   a=0.12 * rcfg.get('alpha', 1.0), flat=0.5, lum=cfg.get('lum', 205) - 8, drag=3.5)

        M = cam.step(Y, boxes)
        parts.step(1 / FPS, M)
        live = any(pp['age'] >= 0 for pp in parts.P)
        shaking = abs(sdy[f]) > 1e-3 or abs(sdx[f]) > 1e-3 or abs(srot[f]) > 1e-5

        if live or shaking:
            touched += 1
            Yf = Y.astype(np.float32); Uf = U.astype(np.float32); Vf = V.astype(np.float32)
            if live:
                D, L = parts.render((h // 2, w // 2))
                mask = person_masks(seg, Y, U, V, 2)
                Yf, Uf, Vf = composite(Yf, Uf, Vf, D, L, mask, cfg, rng)
            if shaking:
                zoom = 1 + 2 * scov[f] / h + 0.002
                # 3-sample motion blur between previous and current shake offsets
                fp = max(f - 1, 0)
                acc = [np.zeros_like(Yf), np.zeros_like(Uf), np.zeros_like(Vf)]
                for wgt, s in ((0.25, 0.5), (0.5, 0.0), (0.25, -0.25)):
                    ddx = sdx[f] + (sdx[fp] - sdx[f]) * s; ddy = sdy[f] + (sdy[fp] - sdy[f]) * s
                    rr = srot[f] + (srot[fp] - srot[f]) * s
                    acc[0] += wgt * warp_plane(Yf, ddx, ddy, rr, zoom, 1.0)
                    acc[1] += wgt * warp_plane(Uf, ddx, ddy, rr, zoom, 0.5)
                    acc[2] += wgt * warp_plane(Vf, ddx, ddy, rr, zoom, 0.5)
                Yf, Uf, Vf = acc
            Y = np.clip(Yf + 0.5, 0, 255).astype(np.uint8)
            U = np.clip(Uf + 0.5, 0, 255).astype(np.uint8)
            V = np.clip(Vf + 0.5, 0, 255).astype(np.uint8)
            enc.stdin.write(Y.tobytes()); enc.stdin.write(U.tobytes()); enc.stdin.write(V.tobytes())
        else:
            enc.stdin.write(buf)
        f += 1
    enc.stdin.close(); enc.wait(); dec.wait()
    import os, shutil
    os.makedirs(OUT, exist_ok=True)
    shutil.move(f'{SCR}/render_tmp_{clip}.mp4', f'{OUT}/{clip}.mp4')
    print(f'clip {clip}: {f} frames, {touched} with VFX', flush=True)

if __name__ == '__main__':
    for c in sys.argv[1:]:
        main(c)
