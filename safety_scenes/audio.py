"""Synthesised soundtrack for the safety segment (48 kHz stereo, same length as timeline.TOTAL).

All sounds are generated here (no samples, no clip audio): tense 120 BPM pulse for the
hazard scenes, a calmer pad for "the safe way", warning buzzers, freeze-frame impacts,
electrical hum / crackle, water, heartbeat, whooshes and UI hits. Ends in silence at 40 s.
Usage: python3 audio.py out.wav
"""
import sys
import wave

import numpy as np
from scipy import signal

SR = 48000
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from timeline import SEGS, T, TOTAL  # noqa: E402

DUR = TOTAL
N = int(SR * DUR)
BEAT = 0.5
L = np.zeros(N)
R = np.zeros(N)


def add(x, t0, gain=1.0, pan=0.0):
    i0 = int(t0 * SR)
    if i0 >= N:
        return
    x = x[: N - i0]
    L[i0:i0 + len(x)] += x * gain * np.sqrt(1 - pan)
    R[i0:i0 + len(x)] += x * gain * np.sqrt(1 + pan)


def tt(d):
    return np.arange(int(d * SR)) / SR


def fade(x, a=0.005, b=0.005):
    na, nb = int(a * SR), int(b * SR)
    if na:
        x[:na] *= np.linspace(0, 1, na)
    if nb:
        x[-nb:] *= np.linspace(1, 0, nb)
    return x


def sos(kind, f, order=2):
    return signal.butter(order, f, btype=kind, fs=SR, output="sos")


def reverb(x, decay=1.6, mix=0.35, seed=1):
    r = np.random.default_rng(seed)
    n = int(decay * SR)
    ir = r.standard_normal(n) * np.exp(-np.arange(n) / SR * 6.9 / decay)
    ir = signal.sosfilt(sos("lowpass", 5000), ir)
    ir /= np.sqrt(np.sum(ir ** 2))
    dry = np.concatenate([x, np.zeros(n)])
    wet = signal.fftconvolve(dry, ir)[: len(dry)]
    return dry * (1 - mix) + wet * mix


def noise(d, seed):
    return np.random.default_rng(seed).standard_normal(int(d * SR))


def impact(size=1.0, seed=0, tail=2.4):
    t = tt(2.0)
    f = 30 + 70 * np.exp(-t * 9)
    sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.2)
    nz = signal.sosfilt(sos("lowpass", 2500), noise(2.0, seed)) * np.exp(-t * 14)
    x = np.tanh(1.5 * (sub + 0.55 * size * nz))
    return reverb(fade(x, 0.001, 0.2), tail, 0.3, seed + 10)


def swept(x, f_lo, f_hi, up=True):
    n = len(x)
    out = np.zeros(n)
    zi = None
    for i in range(0, n, 256):
        p = i / n if up else 1 - i / n
        fc = f_lo + (f_hi - f_lo) * p ** 2
        s = sos("bandpass", [fc * 0.6, min(fc * 1.6, 20000)], 1)
        if zi is None:
            zi = np.zeros((s.shape[0], 2))
        out[i:i + 256], zi = signal.sosfilt(s, x[i:i + 256], zi=zi)
    return out


def whoosh(d=0.5, seed=0, up=False):
    x = swept(noise(d, seed), 300, 7000, up)
    n = len(x)
    env = np.sin(np.linspace(0, np.pi, n)) ** 1.5
    return fade(x * env, 0.01, 0.01)


def riser(d=1.0, seed=3):
    t = tt(d)
    f = 180 * (8 ** (t / d))
    tone = signal.sosfilt(sos("lowpass", 3000), signal.sawtooth(2 * np.pi * np.cumsum(f) / SR)) * 0.25
    return fade((swept(noise(d, seed), 300, 7000, True) + tone) * (t / d) ** 1.6, 0.01, 0.005)


def tape_stop(d=0.45):
    """Pitch-dropping sweep used on freeze frames."""
    t = tt(d)
    f = 900 * np.exp(-t * 7) + 40
    x = signal.sawtooth(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 3)
    return fade(signal.sosfilt(sos("lowpass", 2500), x), 0.002, 0.05)


def buzzer(d=0.32, f=520):
    """Harsh two-tone warning buzzer."""
    t = tt(d)
    x = 0.6 * signal.square(2 * np.pi * f * t) + 0.4 * signal.square(2 * np.pi * f * 1.26 * t)
    x = signal.sosfilt(sos("bandpass", [250, 4000]), x)
    return fade(np.tanh(1.5 * x), 0.004, 0.03)


def beep(f=1500, d=0.07):
    t = tt(d)
    return fade(np.sin(2 * np.pi * f * t), 0.002, 0.02)


def chime(f=880, d=1.6):
    t = tt(d)
    x = sum(a * np.sin(2 * np.pi * f * m * t) * np.exp(-t * k) for a, m, k in [(1, 1, 3), (0.5, 2.0, 5), (0.25, 3.01, 7)])
    return reverb(fade(x, 0.002, 0.2), 1.8, 0.35, 90)


def zap(seed=0, d=0.35):
    r = np.random.default_rng(seed)
    n = int(d * SR)
    x = np.zeros(n)
    i = 0
    while i < n:
        seg = int(r.integers(60, 900))
        if r.random() < 0.6:
            x[i:i + seg] = r.standard_normal(min(seg, n - i)) * r.uniform(0.3, 1.0)
        i += seg + int(r.integers(0, 600))
    x = signal.sosfilt(sos("highpass", 900), x)
    t = np.arange(n) / SR
    x += 0.4 * signal.square(2 * np.pi * 100 * t) * (np.abs(x) > 0.3)
    return fade(x * np.exp(-t * 4), 0.001, 0.02)


def hum(d):
    t = tt(d)
    x = sum(np.sin(2 * np.pi * 50 * k * t) / k for k in (1, 2, 3, 4, 6))
    return signal.sosfilt(sos("lowpass", 800), x)


def heartbeat():
    t = tt(0.5)
    def thump(delay, a):
        tt_ = np.clip(t - delay, 0, None)
        return a * np.sin(2 * np.pi * 50 * tt_) * np.exp(-tt_ * 18) * (t >= delay)
    return fade(thump(0, 1) + thump(0.18, 0.7), 0.001, 0.05)


def kick():
    t = tt(0.45)
    f = 45 + 110 * np.exp(-t * 30)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7)
    return fade(np.tanh(2 * x), 0.0005, 0.05)


def tick(seed):
    t = tt(0.06)
    return signal.sosfilt(sos("highpass", 7000), noise(0.06, seed)) * np.exp(-t * 80)


def pad(d, freqs, cutoff=900, seed=0):
    t = tt(d)
    x = sum(signal.sawtooth(2 * np.pi * f * dt * t + ph) for f in freqs for dt, ph in [(1, 0), (1.004, 1.3), (0.996, 2.1)])
    x = signal.sosfilt(sos("lowpass", cutoff), x / (3 * len(freqs)))
    return x


# ================================================================ timeline (from timeline.py)
def seg(name):
    return next(x for x in SEGS if x["name"] == name)


TENSE_END = T["s3a"]
FREEZES = [(T["s1f"], T["s1c"]), (T["s2f"], T["s3a"])]


def in_freeze(t):
    return any(a <= t < b for a, b in FREEZES)


# ---- music bed: tense pulse until scene 3, calm in scene 3, montage pulse, resolve at the end
for k in range(int(TENSE_END / BEAT)):
    tb = k * BEAT
    fz = in_freeze(tb)
    if not fz or k % 2 == 0:
        add(kick(), tb, 0.45 if not fz else 0.35)
    add(tick(100 + k), tb + BEAT / 2, 0.07, 0.3)
    if not fz:
        add(tick(300 + k), tb + BEAT / 4, 0.035, -0.3)
bass_t = tt(TENSE_END)
step = BEAT / 2
notes = [55.0, 55.0, 65.41, 55.0, 55.0, 55.0, 49.0, 51.91]
freq = np.array([notes[int(x / step) % 8] for x in bass_t])
phase = (bass_t % step) / step
bass = signal.sosfilt(sos("lowpass", 380), signal.sawtooth(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-phase * 4) * np.minimum(phase * 60, 1))
bass *= np.where(np.vectorize(in_freeze)(bass_t[::480]).repeat(480)[: len(bass_t)], 0.45, 1.0)
add(fade(bass, 0.01, 0.4), 0.0, 0.26)
tense = pad(TENSE_END, [110.0, 130.81, 164.81], 700, 1)
add(reverb(fade(tense, 0.05, 0.8), 2.0, 0.4, 2), 0.0, 0.14)
calm_len = T["s4m1"] - T["s3a"]
third = calm_len / 3
calm = np.concatenate([pad(third, [220.0, 261.63, 329.63], 1400), pad(third, [174.61, 220.0, 261.63], 1400),
                       pad(calm_len - 2 * third, [196.0, 261.63, 329.63], 1400)])
ct = np.arange(len(calm)) / SR
calm *= np.clip(ct / 1.0, 0, 1) * np.clip((len(calm) / SR - ct) / 0.6, 0, 1)
add(reverb(calm, 2.5, 0.5, 3), T["s3a"], 0.26)
for k in range(int((calm_len - 1.0) / BEAT)):   # soft pluck arpeggio
    tp = T["s3a"] + 0.5 + k * BEAT
    f = [440.0, 523.25, 659.25, 523.25][k % 4] * (0.8909 if T["s3a"] + third <= tp < T["s3a"] + 2 * third else 1.0)
    t = tt(0.4)
    add(reverb(fade(np.sin(2 * np.pi * f * t) * np.exp(-t * 9), 0.002, 0.05), 1.2, 0.4, 4), tp, 0.05, (-1) ** k * 0.4)
mont_len = T["s4end"] - T["s4m1"]
for k in range(int(mont_len / BEAT)):            # montage pulse
    tb = T["s4m1"] + k * BEAT
    add(kick(), tb, 0.45)
    add(tick(700 + k), tb + BEAT / 2, 0.07, 0.3)
add(reverb(fade(pad(mont_len + 0.2, [110.0, 164.81, 220.0], 900, 5), 0.3, 0.5), 2.0, 0.4, 6), T["s4m1"], 0.14)
end_len = T["end"] - T["s4end"]
final = pad(end_len, [130.81, 196.0, 261.63, 329.63], 1600, 7)
final *= np.clip((end_len - tt(end_len)) / 2.0, 0, 1)
add(reverb(fade(final, 0.05, 0.1), 3.0, 0.5, 8), T["s4end"], 0.26)

# ---- scene 1: NO SMOKING
f0 = T["s1f"]
add(riser(1.0, 10), f0 - 1.0, 0.35)
add(impact(1.1, 11), f0, 0.85)
add(tape_stop(), f0, 0.25)
for k in range(3):
    add(buzzer(0.3, 520), f0 + 0.5 * k, 0.20, (-1) ** k * 0.3)
add(impact(0.5, 12), f0 + 0.25, 0.35)
add(beep(1300, 0.06), f0 + 1.9, 0.10)
add(whoosh(0.4, 13, up=True), T["s1c"] - 0.15, 0.18)
add(beep(1300, 0.06), f0 + 3.4, 0.10)
for k in range(4):                   # soft warning pulses while the footage runs on
    add(buzzer(0.18, 440), T["s1c"] + 0.8 + k * 1.2, 0.06)

# ---- scene 2: ELECTRICAL DANGER
for name, sd in [("s2box", 20), ("s2b1", 21), ("s2c1", 22)]:
    add(whoosh(0.35, sd), T[name] - 0.13, 0.35, 0.3)
hl = T["s3a"] - T["s2box"]
h = hum(hl)
ht = tt(hl)
h *= np.clip(ht / 0.5, 0, 1) * np.clip((hl - ht) / 0.5, 0, 1)
h *= np.where((ht + T["s2box"] >= T["s2b1"]) & (ht + T["s2box"] < T["s2c1"]), 0.25, 1.0)  # quieter at the tap
add(h, T["s2box"], 0.06)
wl = T["s2c1"] - T["s2b1"] - 1.2
water = signal.sosfilt(sos("bandpass", [600, 6000]), noise(wl, 30))
water *= 0.7 + 0.3 * np.abs(np.sin(tt(wl) * 37))
add(fade(water, 0.3, 0.6), T["s2b1"] + 1.0, 0.10, -0.2)
rng = np.random.default_rng(31)
for k in range(24):                  # droplets in the slow-motion part
    t = tt(0.09)
    f = rng.uniform(900, 1600) * np.exp(-t * 18) + 400
    add(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 40), T["s2b2"] + 0.2 + k * 0.24, 0.05, rng.uniform(-0.5, 0.5))
c2 = T["s2c2"]
for tb in np.cumsum([0.0, 0.62, 0.55, 0.48, 0.42]):
    add(heartbeat(), c2 - 0.3 + tb, 0.55)
for k in range(4):
    add(zap(40 + k, 0.2), c2 + k * 0.5, 0.05 + 0.03 * k, 0.4)
f0, f1 = T["s2f"], T["s3a"]
add(riser(0.8, 41), f0 - 0.8, 0.35)
add(impact(1.3, 42), f0, 0.95)
add(tape_stop(), f0, 0.25)
for k in range(3):
    add(zap(50 + k, 0.4), f0 + 0.4 * k, 0.30, (-1) ** k * 0.4)
    add(buzzer(0.28, 600), f0 + 0.4 * k, 0.18)
add(impact(0.6, 55), f0 + 0.25, 0.35)
add(impact(0.5, 56), f0 + 0.65, 0.30)
add(impact(0.5, 57), f0 + 2.0, 0.30)
for k in range(int((f1 - f0 - 2.0) / 0.6)):     # slow heartbeat under the freeze
    add(heartbeat(), f0 + 1.5 + k * 0.6, 0.35)
for k in range(3):
    add(beep(1800, 0.06), f0 + 4.0 + k * 0.17, 0.12)
add(zap(60, 0.3), f0 + 4.0, 0.18)
add(riser(0.7, 61), f1 - 0.7, 0.25)

# ---- scene 3: THE SAFE WAY
add(whoosh(0.8, 70), f1 - 0.05, 0.35)
add(impact(0.4, 71), f1, 0.35)
add(whoosh(0.6, 72), T["s3b"] - 0.3, 0.15)
add(chime(880), T["s3b"] + 0.4, 0.16)
add(chime(659.25), T["s3b"] + 1.6, 0.12)
add(chime(1046.5), T["s3b"] + 6.4, 0.16)

# ---- scene 4: OUTRO
for k, name in enumerate(["s4m1", "s4m2", "s4m3"]):
    add(whoosh(0.35, 80 + k), T[name] - 0.2, 0.30, (-1) ** k * 0.4)
    add(impact(0.7, 85 + k), T[name] + 0.1, 0.45)
add(whoosh(0.6, 90), T["s4end"] - 0.2, 0.25)
add(impact(0.9, 91, 3.0), T["s4end"] + 0.2, 0.55)
add(chime(523.25, 2.2), T["s4end"] + 0.8, 0.14)

# ================================================================ master
mix = np.stack([L, R], 1)
mix = signal.sosfilt(sos("highpass", 25), mix, axis=0)
mix = mix / np.max(np.abs(mix)) * 2.6            # drive into a soft limiter (~ -14 LUFS,
mix = np.tanh(mix) / np.tanh(2.6)                 # matching the intro's level)
mix *= 10 ** (-1.8 / 20)
tl = np.arange(N) / SR
mix *= np.clip((DUR - 0.1 - tl) / 1.2, 0, 1)[:, None] ** 1.5  # smooth fade to silence at the end
mix *= np.clip(tl / 0.02, 0, 1)[:, None]                      # no click at the cut-in

out = sys.argv[1] if len(sys.argv) > 1 else "segment_audio.wav"
with wave.open(out, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix * 32767).astype("<i2").tobytes())
print("wrote", out)
