"""Shared edit timeline for the safety segment (used by scenes.py and audio.py).

Every clip plays in full at real speed (A 8.07 s, B 9.60 s), except where a hand is at the
distribution box (the brief says never to show contact): clip C 4.10-6.00 s and clip D
10.00-10.75 s are left out. That is 35.35 s of real-time footage. On top of it come 40.0 s of added
material: slow-motion extensions, freeze-frames with warnings, a box close-up, the montage
and the end screen. Total = 75.35 s.

Segment fields: name, clip, s0 (source start, s), s1 (source end; None = freeze), dur (output
seconds; for real-time segments dur = s1 - s0), c0/c1 camera (cx, cy, zoom) in source pixels,
tr/trd transition into the segment (type, frames).
"""
SRC_FPS = 60
CLIP_LEN = {"A": 484 / 60, "B": 576 / 60, "C": 516 / 60, "D": 704 / 60}
FOOTAGE = 35.35         # real-time footage shown
ADDED = 40.0            # added material
TOTAL = FOOTAGE + ADDED  # 75.35 s


def rt(name, clip, s0, s1, c0, c1, **kw):
    return dict(name=name, clip=clip, s0=s0, s1=s1, dur=s1 - s0, c0=c0, c1=c1, **kw)


def slow(name, clip, s0, s1, dur, c0, c1, **kw):
    return dict(name=name, clip=clip, s0=s0, s1=s1, dur=dur, c0=c0, c1=c1, **kw)


def freeze(name, clip, s, dur, c0, c1, **kw):
    return dict(name=name, clip=clip, s0=s, s1=None, dur=dur, c0=c0, c1=c1, **kw)


A_END, B_END, C_END, D_END = CLIP_LEN["A"], CLIP_LEN["B"], CLIP_LEN["C"], CLIP_LEN["D"]

SEGS = [
    # SCENE 1 - NO SMOKING (clip A in full)
    rt("s1a", "A", 0.00, 1.30, (536, 960, 1.00), (560, 1000, 1.06)),
    slow("s1b", "A", 1.30, 3.15, 3.70, (560, 1000, 1.06), (820, 1045, 1.70), ease="in"),
    freeze("s1f", "A", 3.15, 5.00, (820, 1045, 1.70), (820, 1045, 1.88)),
    rt("s1c", "A", 3.15, 4.50, (560, 900, 1.15), (560, 880, 1.20), tr="flash", trd=4),
    slow("s1d", "A", 4.50, 6.00, 3.00, (600, 800, 1.20), (620, 760, 1.30), tr="dissolve", trd=6),
    rt("s1e", "A", 6.00, A_END, (560, 900, 1.10), (536, 960, 1.00), tr="dissolve", trd=6),
    # SCENE 2 - WET HANDS: ELECTRICAL DANGER (clip B in full, clip C up to the freeze)
    slow("s2box", "C", 7.80, 8.55, 2.00, (375, 950, 2.05), (380, 950, 2.50), tr="whip", trd=8),
    rt("s2b1", "B", 0.00, 3.50, (536, 960, 1.00), (560, 1100, 1.12), tr="whip", trd=6),
    slow("s2b2", "B", 3.50, 6.50, 6.00, (540, 1330, 1.25), (520, 1400, 1.55), tr="dissolve", trd=6),
    rt("s2b3", "B", 6.50, B_END, (560, 1150, 1.15), (536, 960, 1.00), tr="dissolve", trd=6),
    rt("s2c1", "C", 0.00, 3.30, (536, 960, 1.00), (540, 960, 1.15), tr="whip", trd=6),
    slow("s2c2", "C", 3.30, 4.10, 2.50, (540, 960, 1.18), (270, 960, 2.00)),
    freeze("s2f", "C", 4.10, 9.00, (270, 960, 2.00), (260, 960, 2.28)),
    # SCENE 3 - THE SAFE WAY (clip C from 6.00 s, clip D in full)
    rt("s3a", "C", 6.00, C_END, (470, 1000, 1.32), (520, 1000, 1.15), tr="flash", trd=5),
    slow("s3b", "D", 0.00, 6.00, 12.00, (400, 860, 1.35), (400, 880, 1.52), tr="dissolve", trd=12),
    rt("s3c", "D", 6.00, 10.00, (520, 960, 1.05), (540, 970, 1.07), tr="dissolve", trd=8),
    # D 10.00-10.75 s is left out: the hand goes up to the distribution box there
    rt("s3d", "D", 10.75, D_END, (560, 980, 1.07), (560, 980, 1.09), tr="dissolve", trd=6),
    # SCENE 4 - OUTRO montage + end screen
    slow("s4m1", "A", 2.25, 2.95, 2.20, (760, 1000, 1.35), (760, 1000, 1.52), tr="zoom", trd=7),
    slow("s4m2", "C", 3.55, 4.05, 2.20, (330, 960, 1.60), (300, 960, 1.82), tr="zoom", trd=7),
    slow("s4m3", "D", 10.80, 11.70, 2.20, (560, 1000, 1.10), (560, 1000, 1.22), tr="zoom", trd=7),
    dict(name="s4end", clip="END", s0=0, s1=None, dur=None, c0=None, c1=None, tr="dissolve", trd=9),
]

# end screen takes whatever is left so the total is exact
SEGS[-1]["dur"] = round(TOTAL - sum(s["dur"] for s in SEGS[:-1]), 6)
T = {}
_t = 0.0
for _s in SEGS:
    _s["t0"] = _t
    _t += _s["dur"]
    _s["t1"] = _t
    T[_s["name"]] = _s["t0"]
T["end"] = _t

_footage = sum(s["s1"] - s["s0"] for s in SEGS if s["s1"] is not None and s["name"] in
               ("s1a", "s1b", "s1c", "s1d", "s1e", "s2b1", "s2b2", "s2b3", "s2c1", "s2c2", "s3a", "s3b", "s3c", "s3d"))
assert abs(_footage - FOOTAGE) < 1e-6, _footage
assert abs(T["end"] - TOTAL) < 1e-6 and SEGS[-1]["dur"] > 2.5, (T["end"], SEGS[-1]["dur"])

if __name__ == "__main__":
    for s in SEGS:
        print("%-6s %-3s %6.2f - %6.2f  (%.2f s)" % (s["name"], s["clip"], s["t0"], s["t1"], s["dur"]))
    print("footage %.2f + added %.2f = %.2f s" % (_footage, T["end"] - _footage, T["end"]))
