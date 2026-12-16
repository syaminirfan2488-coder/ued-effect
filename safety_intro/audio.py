"""Synthesised soundtrack for the UiTM PERLIS SAFETY ALERT intro (15 s, 48 kHz stereo).

Everything is generated from scratch (no samples), so there are no licensing issues:
  * EAS-style attention signal (853 Hz + 960 Hz dual tone), the real broadcast alert sound
  * impacts / sub drops, risers, whooshes, glitch crackles, UI beeps
  * a dark 120 BPM pulse bed (kick, bass, pad, ticks) from 3 s onwards
"""
import sys
import wave

import numpy as np
from scipy import signal

SR = 48000
DUR = 15.0
N = int(SR * DUR)
BPM = 120
BEAT = 60 / BPM
rng = np.random.default_rng(7)

L = np.zeros(N)
R = np.zeros(N)


def add(x, t0, gain=1.0, pan=0.0):
    i0 = int(t0 * SR)
    if i0 >= N:
        return
    x = x[: N - i0]
    gl = gain * np.sqrt(0.5 * (1 - pan))
    gr = gain * np.sqrt(0.5 * (1 + pan))
    L[i0:i0 + len(x)] += x * gl * 1.414
    R[i0:i0 + len(x)] += x * gr * 1.414


def tt(dur):
    return np.arange(int(dur * SR)) / SR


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
    wet = signal.fftconvolve(np.concatenate([x, np.zeros(n)]), ir)[: len(x) + n]
    dry = np.concatenate([x, np.zeros(n)])
    return dry * (1 - mix) + wet * mix


# ---------------------------------------------------------------- sound design
def eas_tone(dur):
    t = tt(dur)
    x = 0.5 * (np.sin(2 * np.pi * 853 * t) + np.sin(2 * np.pi * 960 * t))
    x = np.tanh(1.6 * x) / np.tanh(1.6)              # slight broadcast saturation
    x = signal.sosfilt(sos("bandpass", [300, 3400], 2), x)  # "transmitted" band
    return fade(x, 0.004, 0.01)


def impact(size=1.0, seed=0):
    d = 2.2
    t = tt(d)
    f = 30 + 70 * np.exp(-t * 9)
    sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.2)
    r = np.random.default_rng(seed)
    nz = r.standard_normal(len(t)) * np.exp(-t * 14)
    nz = signal.sosfilt(sos("lowpass", 2500), nz)
    x = sub * 1.0 + nz * 0.55 * size
    x = np.tanh(1.5 * x)
    return reverb(fade(x, 0.001, 0.2), 2.4, 0.3, seed + 10)


def whoosh(dur=0.6, up=True, seed=0):
    r = np.random.default_rng(seed)
    n = int(dur * SR)
    x = r.standard_normal(n)
    out = np.zeros(n)
    blk = 256
    zi = None
    for i in range(0, n, blk):
        p = i / n
        p = p if up else 1 - p
        fc = 300 + 7000 * p ** 2
        s = sos("bandpass", [fc * 0.6, min(fc * 1.6, 20000)], 1)
        if zi is None or zi.shape != (s.shape[0], 2):
            zi = np.zeros((s.shape[0], 2))
        out[i:i + blk], zi = signal.sosfilt(s, x[i:i + blk], zi=zi)
    env = np.sin(np.linspace(0, np.pi, n)) ** 1.5 if not up else np.linspace(0, 1, n) ** 2
    return fade(out * env, 0.01, 0.01)


def riser(dur=1.0, seed=3):
    t = tt(dur)
    f = 200 * (8 ** (t / dur))
    tone = signal.sawtooth(2 * np.pi * np.cumsum(f) / SR) * 0.25
    tone = signal.sosfilt(sos("lowpass", 3000), tone)
    return fade((whoosh(dur, True, seed) + tone) * (t / dur) ** 1.5, 0.01, 0.005)


def beep(f=1500, dur=0.07):
    t = tt(dur)
    return fade(np.sin(2 * np.pi * f * t) * 0.8 + 0.2 * np.sign(np.sin(2 * np.pi * f * t)), 0.002, 0.02)


def glitch_sfx(dur=0.18, seed=0):
    r = np.random.default_rng(seed)
    n = int(dur * SR)
    x = np.zeros(n)
    i = 0
    while i < n:
        seg = r.integers(200, 1500)
        kind = r.integers(3)
        if kind == 0:
            x[i:i + seg] = r.standard_normal(min(seg, n - i)) * 0.6
        elif kind == 1:
            f = r.uniform(200, 3000)
            x[i:i + seg] = np.sign(np.sin(2 * np.pi * f * np.arange(min(seg, n - i)) / SR)) * 0.4
        i += seg
    x = np.round(x * 6) / 6                        # bitcrush
    return fade(signal.sosfilt(sos("highpass", 400), x), 0.001, 0.01)


def kick():
    t = tt(0.45)
    f = 45 + 110 * np.exp(-t * 30)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7)
    click = rng.standard_normal(len(t)) * np.exp(-t * 300) * 0.3
    return fade(np.tanh(2 * (x + click)), 0.0005, 0.05)


def tick(seed):
    r = np.random.default_rng(seed)
    t = tt(0.06)
    x = signal.sosfilt(sos("highpass", 7000), r.standard_normal(len(t))) * np.exp(-t * 80)
    return x


def tone_low(dur, f, seed):
    """Detuned, filtered saw stack: dark pad."""
    t = tt(dur)
    x = sum(signal.sawtooth(2 * np.pi * f * d * t + p) for d, p in [(1, 0), (1.004, 1), (0.996, 2)]) / 3
    return signal.sosfilt(sos("lowpass", 700), x)


# ---------------------------------------------------------------- timeline
# 0.0–3.0  Opening: black, alert signal, flashing red, ATTENTION! ATTENTION!
add(impact(0.8, 1), 0.20, 0.55)
add(eas_tone(0.55), 0.20, 0.42)
add(eas_tone(0.55), 0.95, 0.42)
add(eas_tone(0.75), 1.70, 0.42)
add(beep(1800, 0.05), 0.95, 0.12, -0.6)
add(beep(1800, 0.05), 1.70, 0.12, 0.6)
# low siren wail under the alert
t = tt(2.8)
wail = signal.sawtooth(2 * np.pi * np.cumsum(220 + 90 * np.sin(2 * np.pi * 0.55 * t - np.pi / 2)) / SR, 0.5)
wail = signal.sosfilt(sos("lowpass", 900), wail) * np.minimum(t / 0.6, 1)
add(reverb(fade(wail, 0.05, 0.3), 1.5, 0.5, 4), 0.20, 0.10)
add(riser(0.9, 5), 2.10, 0.45)
add(glitch_sfx(0.25, 3), 2.86, 0.35)

# 3.0–7.0  Title reveal
add(impact(1.2, 2), 3.00, 0.8)
add(whoosh(0.7, False, 6), 3.00, 0.3, -0.3)
add(beep(2200, 0.04), 3.30, 0.08, 0.4)
add(beep(2200, 0.04), 3.55, 0.08, -0.4)
add(beep(2600, 0.04), 3.85, 0.08, 0.0)
for gt, s in [(4.70, 11), (5.80, 12), (6.55, 13)]:
    add(glitch_sfx(0.15, s), gt, 0.22, rng.uniform(-0.5, 0.5))
add(riser(0.7, 7), 6.30, 0.35)

# 7.0–12.0  Investigation: cuts on every beat
add(impact(1.0, 3), 7.00, 0.6)
for k in range(10):
    tc = 7.0 + k * BEAT
    add(whoosh(0.22, False, 20 + k), tc - 0.05, 0.22, (-1) ** k * 0.5)
    add(beep(1200 + 150 * (k % 3), 0.035), tc + 0.18, 0.08, (-1) ** (k + 1) * 0.4)
for k, tw in enumerate([8.5, 9.5, 10.5]):              # ONE HAZARD / ONE RISK / ONE SOLUTION
    add(impact(0.6, 30 + k), tw, 0.45)
add(riser(0.8, 9), 11.2, 0.4)
add(glitch_sfx(0.2, 40), 11.88, 0.3)

# 12.0–15.0  Transition to presentation
for k, tw in enumerate([12.0, 12.5, 13.0]):
    add(impact(0.7, 50 + k), tw, 0.5)
    add(beep(1600 + 300 * k, 0.06), tw, 0.12)
add(riser(0.6, 11), 13.45, 0.4)
add(whoosh(0.5, False, 60), 14.0, 0.35)
add(impact(1.3, 61), 14.05, 0.85)

# music bed 3.0–14.0
for k in range(int((14.0 - 3.0) / BEAT)):
    tb = 3.0 + k * BEAT
    if tb >= 7.0 or k % 2 == 0:
        add(kick(), tb, 0.55)
    add(tick(100 + k), tb + BEAT / 2, 0.10, 0.3)
    if tb >= 7.0:
        add(tick(200 + k), tb + BEAT / 4, 0.05, -0.3)
        add(tick(300 + k), tb + 3 * BEAT / 4, 0.05, 0.3)

# 8th-note bass with sidechain feel
bass_t = tt(11.0)
step = BEAT / 2
notes = [55.0, 55.0, 55.0, 65.41, 55.0, 55.0, 49.0, 51.91]  # A1 .. C2 .. G1 .. G#1
freq = np.array([notes[int(x / step) % 8] for x in bass_t])
saw = signal.sawtooth(2 * np.pi * np.cumsum(freq) / SR)
phase = (bass_t % step) / step
env = np.exp(-phase * 4) * np.minimum(phase * 60, 1)
bass = signal.sosfilt(sos("lowpass", 420), saw * env)
bass *= np.clip((bass_t - 0) / 0.3, 0, 1)
add(bass, 3.0, 0.30)

pad = sum(tone_low(11.6, f, i) for i, f in enumerate([110.0, 130.81, 164.81, 220.0])) / 4
pt = tt(11.6)
pad *= np.clip(pt / 2.0, 0, 1) * np.clip((11.6 - pt) / 1.2, 0, 1)
pad *= 0.6 + 0.4 * (np.sin(2 * np.pi * pt / BEAT - np.pi / 2) * 0.5 + 0.5)
add(reverb(pad, 2.0, 0.4, 70), 3.0, 0.16, -0.2)
add(reverb(pad[::-1][::-1] * 1.0, 2.0, 0.4, 71), 3.02, 0.12, 0.2)

# ---------------------------------------------------------------- master
mix = np.stack([L, R], 1)
mix = signal.sosfilt(sos("highpass", 25), mix, axis=0)
peak = np.max(np.abs(mix))
mix = mix / peak * 1.25
mix = np.tanh(mix) / np.tanh(1.25)                      # soft limiter
mix *= 10 ** (-1.0 / 20)
end = np.clip((DUR - np.arange(N) / SR) / 0.35, 0, 1)   # tail fade
mix *= end[:, None]

out = sys.argv[1] if len(sys.argv) > 1 else "intro_audio.wav"
with wave.open(out, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix * 32767).astype("<i2").tobytes())
print("wrote", out)
