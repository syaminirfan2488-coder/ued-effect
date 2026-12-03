"""Summarise pose tracks for a clip and estimate landing frames.
usage: tracks.py CLIP [t0 t1]   -> prints tracks; with window, prints ankle-y per frame for each track
"""
import sys, json
W = '/tmp/claude-0/-home-user-ued-effect/39894a06-2d58-5baf-b8e5-ccd361b6db28/scratchpad'
c = sys.argv[1]
P = json.load(open(f'{W}/pose/{c}.json'))
FPS = 60.0
tr = {}
for f, fr in enumerate(P):
    for p in fr:
        tr.setdefault(p['id'], []).append((f, p))
if len(sys.argv) == 2:
    for i, L in sorted(tr.items()):
        if len(L) < 10: continue
        f0, f1 = L[0][0], L[-1][0]
        b0, b1 = L[0][1]['box'], L[-1][1]['box']
        print(f"id {i:3d} frames {f0}-{f1} ({f0/FPS:.2f}-{f1/FPS:.2f}s) n={len(L)} "
              f"cx {((b0[0]+b0[2])/2):.0f}->{((b1[0]+b1[2])/2):.0f} h {b0[3]-b0[1]:.0f}")
else:
    t0, t1 = float(sys.argv[2]), float(sys.argv[3])
    ids = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else None
    for f in range(int(t0*FPS), min(int(t1*FPS), len(P))):
        row = []
        for p in P[f]:
            if ids and p['id'] not in ids: continue
            k = p['kp']; la, ra = k[15], k[16]
            b = p['box']
            row.append(f"[{p['id']}] box_bot {b[3]:.0f} La {la[1]:.0f}({la[2]:.1f}) Ra {ra[1]:.0f}({ra[2]:.1f}) cx {(b[0]+b[2])/2:.0f}")
        print(f"{f:4d} {f/FPS:6.3f}  " + "  ".join(row))

def landing(P, pid, t_hint, win=0.6):
    """Find takeoff/peak/landing frames for track pid near t_hint using mean ankle height."""
    import numpy as np
    f0, f1 = int((t_hint - win) * FPS), int((t_hint + win) * FPS)
    ys = {}
    for f in range(max(f0, 0), min(f1, len(P))):
        for p in P[f]:
            if p['id'] == pid:
                k = p['kp']
                v = [k[i][1] for i in (15, 16) if k[i][2] > 0.3]
                if v: ys[f] = max(v)          # lowest foot = last to leave / first to land
    fs = sorted(ys); y = np.array([ys[f] for f in fs])
    if len(y) < 10: return None
    base = np.percentile(y, 85)
    ipk = int(np.argmin(y)); h = base - y[ipk]
    land = next((fs[i] for i in range(ipk, len(fs)) if y[i] >= base - max(0.25 * h, 4)), None)
    take = next((fs[i] for i in range(ipk, -1, -1) if y[i] >= base - max(0.25 * h, 4)), None)
    return dict(takeoff=take, peak=fs[ipk], land=land, height_px=round(float(h), 1), land_t=land / FPS if land else None)
