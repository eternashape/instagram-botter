#!/usr/bin/env python3
"""
Tech house chord-stab loop generator — 130 BPM, F minor, 16 bars.

Renders a fully produced, seamlessly looping stab/pluck part in the
Chris Stussy / Riordan / KETTAMA lane:

  * detuned 5-voice saw stack + sub square, per-note resonant LP filter
    envelope (the "pluck")
  * offbeat 8th-note bounce pattern with 16th swing + humanization
  * saturation -> EQ (HPF for kick/bass room, mud cut, presence lift,
    warm top roll-off) -> chorus width -> dotted-8th ping-pong delay ->
    plate-ish reverb -> quarter-note sidechain pump
  * FX tail is wrapped back to bar 1 so the file loops perfectly

Outputs 24-bit 44.1 kHz stereo WAVs:
  pluck_loop_130_Fmin_16bar_FULL.wav  (produced, drop-in ready)
  pluck_loop_130_Fmin_16bar_DRY.wav   (no delay/reverb/sidechain, for
                                       processing with your own FX)
"""

import os
import wave

import numpy as np
from scipy import signal

SR = 44100
BPM = 130.0
BEAT = 60.0 / BPM              # 0.4615 s
BAR = 4 * BEAT
STEP = BEAT / 4                # 16th note
N_BARS = 16
LOOP_LEN = int(round(N_BARS * BAR * SR))
TAIL = int(4.0 * SR)           # extra render time for FX tail (wrapped)

rng = np.random.default_rng(1305)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def midi_to_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


# ---------------------------------------------------------------- synth voice

def render_note(midi, dur, vel, brightness=1.0):
    """One stab voice: detuned saws + sub square through a swept resonant LP.

    Returns a mono float array (note + short release tail).
    """
    n = int((dur + 0.35) * SR)
    t = np.arange(n) / SR
    f0 = midi_to_hz(midi)

    # slow analog-style pitch drift
    drift = 1.0 + 0.0006 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6.28))

    detunes_cents = [-9.0, -4.0, 0.0, 4.5, 9.5]
    osc = np.zeros(n)
    for c in detunes_cents:
        f = f0 * (2 ** (c / 1200.0)) * drift
        phase = np.cumsum(f) / SR + rng.uniform(0, 1)
        osc += (2.0 * (phase % 1.0) - 1.0) / len(detunes_cents)

    # one octave down, quiet, for body
    fsub = 0.5 * f0 * drift
    ph = np.cumsum(fsub) / SR + rng.uniform(0, 1)
    osc += 0.22 * np.sign(np.sin(2 * np.pi * ph))

    # resonant lowpass with plucky envelope (block-processed biquad sweep)
    base = 320.0
    peak = base + (1400.0 + 4200.0 * vel) * brightness
    fenv_tau = 0.11
    block = 64
    q = 1.35
    zi = None
    out = np.empty(n)
    for start in range(0, n, block):
        end = min(start + block, n)
        tt = start / SR
        cut = base + (peak - base) * np.exp(-tt / fenv_tau)
        cut = min(cut, SR * 0.45)
        w0 = 2 * np.pi * cut / SR
        alpha = np.sin(w0) / (2 * q)
        cw = np.cos(w0)
        b = np.array([(1 - cw) / 2, 1 - cw, (1 - cw) / 2])
        a = np.array([1 + alpha, -2 * cw, 1 - alpha])
        b, a = b / a[0], a / a[0]
        if zi is None:
            zi = signal.lfiltic(b, a, [0.0], [0.0])
        seg, zi = signal.lfilter(b, a, osc[start:end], zi=zi)
        out[start:end] = seg

    # amp envelope: 3 ms attack, exp decay, gate at dur, 50 ms release
    env = np.minimum(t / 0.003, 1.0) * np.exp(-t / 0.19)
    rel = np.ones(n)
    gate = int(dur * SR)
    rel[gate:] = np.exp(-(t[gate:] - t[gate]) / 0.05)
    env *= rel

    return out * env * vel


# ------------------------------------------------------------------- pattern

FM9 = [53, 56, 60, 63, 67]        # F3 Ab3 C4 Eb4 G4
BBM9 = [58, 61, 65, 68, 72]       # Bb3 Db4 F4 Ab4 C5

# (step_in_bar, chord, velocity, length_in_16ths) for a 4-bar core phrase
CORE = {
    0: [(2, FM9, 0.95, 1.6), (6, FM9, 0.72, 1.2), (10, FM9, 0.90, 1.6),
        (14, FM9, 0.68, 1.0)],
    1: [(2, FM9, 0.95, 1.6), (7, FM9, 0.60, 0.9), (10, FM9, 0.85, 1.5),
        (13, FM9, 0.55, 0.8), (15, FM9, 0.68, 1.0)],
    2: [(2, FM9, 0.95, 1.6), (6, FM9, 0.72, 1.2), (10, FM9, 0.90, 1.6),
        (14, FM9, 0.68, 1.0)],
    3: [(2, FM9, 0.95, 1.6), (6, FM9, 0.68, 1.0), (10, BBM9, 0.92, 1.9),
        (14, BBM9, 0.75, 1.3)],
}

# sparse answering pluck line in the top octave, bars 9-16 only
TOP_PLUCKS = [   # (bar, step, midi, vel)
    (8, 14, 75, 0.55),   # Eb5
    (10, 6, 72, 0.50),   # C5
    (12, 14, 77, 0.55),  # F5
    (14, 6, 75, 0.50),   # Eb5
    (15, 12, 68, 0.45),  # Ab4 walk-down into the loop point
]

SWING = 0.013      # seconds added to odd 16th steps (~56% swing)


def build_dry():
    total = LOOP_LEN + TAIL
    mix = np.zeros(total)

    for bar in range(N_BARS):
        phrase_bar = bar % 4
        # second half: open the filter slightly for development
        bright = 1.0 if bar < 8 else 1.18
        for step, chord, vel, ln in CORE[phrase_bar]:
            t0 = bar * BAR + step * STEP
            if step % 2 == 1:
                t0 += SWING
            t0 += rng.uniform(-0.002, 0.002)          # humanize
            v = vel * rng.uniform(0.95, 1.05)
            dur = ln * STEP
            i0 = int(t0 * SR)
            for note in chord:
                seg = render_note(note, dur, v, bright)
                j = min(i0 + len(seg), total)
                mix[i0:j] += seg[: j - i0] / len(chord)

    for bar, step, midi, vel in TOP_PLUCKS:
        t0 = bar * BAR + step * STEP + (SWING if step % 2 else 0.0)
        i0 = int(t0 * SR)
        seg = render_note(midi, STEP * 1.2, vel, 1.4) * 0.8
        j = min(i0 + len(seg), total)
        mix[i0:j] += seg[: j - i0]

    return mix


# ----------------------------------------------------------------------- FX

def peaking_eq(x, f0, gain_db, q):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / SR
    alpha = np.sin(w0) / (2 * q)
    cw = np.cos(w0)
    b = np.array([1 + alpha * A, -2 * cw, 1 - alpha * A])
    a = np.array([1 + alpha / A, -2 * cw, 1 - alpha / A])
    return signal.lfilter(b / a[0], a / a[0], x, axis=-1)


def master_eq(x):
    # HPF 24 dB/oct @ 140 Hz — leaves the kick/bass pocket clean
    sos = signal.butter(4, 140, "hp", fs=SR, output="sos")
    x = signal.sosfilt(sos, x, axis=-1)
    x = peaking_eq(x, 340, -2.5, 1.1)     # scoop box/mud
    x = peaking_eq(x, 2300, 1.6, 0.9)     # presence / knuckle
    x = peaking_eq(x, 7500, -1.0, 1.0)    # tame saw fizz
    # gentle warm top roll-off (dusty, not hi-fi bright)
    sos = signal.butter(1, 15000, "lp", fs=SR, output="sos")
    return signal.sosfilt(sos, x, axis=-1)


def chorus_stereo(x):
    """Mono in -> stereo out. Two modulated taps, opposite phase per side."""
    n = len(x)
    t = np.arange(n) / SR
    out = np.zeros((2, n))
    idx = np.arange(n)
    for ch, (d0, rate, ph) in enumerate([(0.0125, 0.31, 0.0),
                                         (0.0171, 0.43, np.pi)]):
        d = (d0 + 0.0022 * np.sin(2 * np.pi * rate * t + ph)) * SR
        pos = idx - d
        p0 = np.clip(pos.astype(int), 0, n - 1)
        p1 = np.clip(p0 + 1, 0, n - 1)
        frac = pos - p0
        wet = x[p0] * (1 - frac) + x[p1] * frac
        out[ch] = 0.78 * x + 0.45 * wet
    return out


def pingpong_delay(st, wet=0.30):
    """Dotted-8th ping-pong, repeats get darker and thinner each pass."""
    d = int(round(3 * STEP * SR))
    n = st.shape[1]
    tap = 0.5 * (st[0] + st[1])
    sos_lp = signal.butter(2, 4200, "lp", fs=SR, output="sos")
    sos_hp = signal.butter(2, 280, "hp", fs=SR, output="sos")
    out = st.copy()
    fb = 0.42
    for k in range(1, 7):
        tap = signal.sosfilt(sos_lp, tap)
        tap = signal.sosfilt(sos_hp, tap)
        echo = np.zeros(n)
        off = k * d
        if off >= n:
            break
        echo[off:] = tap[: n - off] * (fb ** k) / fb
        side = k % 2  # ping L, pong R
        out[side] += wet * echo * 1.0
        out[1 - side] += wet * echo * 0.35
    return out


def schroeder_reverb(st, wet=0.13):
    n = st.shape[1]
    pre = int(0.021 * SR)
    sos_lp = signal.butter(2, 5200, "lp", fs=SR, output="sos")
    sos_hp = signal.butter(2, 320, "hp", fs=SR, output="sos")
    out = st.copy()
    for ch in range(2):
        x = np.zeros(n)
        x[pre:] = st[ch][: n - pre]
        x = signal.sosfilt(sos_lp, x)
        x = signal.sosfilt(sos_hp, x)
        acc = np.zeros(n)
        combs = [1557, 1617, 1491, 1422]
        if ch == 1:
            combs = [c + 23 for c in combs]
        for d in combs:
            g = 0.74
            b = np.zeros(d + 1); b[d] = 1.0
            a = np.zeros(d + 1); a[0] = 1.0; a[d] = -g
            acc += signal.lfilter(b, a, x)
        for d, g in [(225, 0.5), (556, 0.5)]:
            b = np.zeros(d + 1); b[0] = -g; b[d] = 1.0
            a = np.zeros(d + 1); a[0] = 1.0; a[d] = -g
            acc = signal.lfilter(b, a, acc)
        out[ch] += wet * acc / 4.0
    return out


def sidechain_pump(st, depth=0.72):
    """Quarter-note duck, as if riding a 4/4 kick. Periodic -> loop-safe."""
    n = st.shape[1]
    t = (np.arange(n) / SR) % BEAT
    s = np.clip((t - 0.012) / (0.62 * BEAT), 0.0, 1.0)
    s = s * s * (3 - 2 * s)                     # smoothstep recovery
    g = (1.0 - depth) + depth * s
    # smooth the duck's onset over 4 ms so beat/loop boundaries never click
    a = np.clip(t / 0.004, 0.0, 1.0)
    a = a * a * (3 - 2 * a)
    g = 1.0 - a * (1.0 - g)
    return st * g


def saturate(x, drive=1.7):
    return np.tanh(drive * x) / np.tanh(drive)


def wrap_tail(st):
    body = st[:, :LOOP_LEN].copy()
    tail = st[:, LOOP_LEN:]
    m = min(tail.shape[1], LOOP_LEN)
    body[:, :m] += tail[:, :m]
    return body


def write_wav24(path, st, peak_db=-1.5):
    peak = np.max(np.abs(st))
    st = st / peak * (10 ** (peak_db / 20))
    st = np.tanh(st * 1.02) / np.tanh(1.02)     # safety soft clip
    ints = np.clip(st * 8388607.0, -8388608, 8388607).astype(np.int32)
    inter = np.empty(ints.shape[1] * 2, dtype=np.int32)
    inter[0::2], inter[1::2] = ints[0], ints[1]
    raw = inter.astype("<i4").tobytes()
    b = bytearray()
    for i in range(0, len(raw), 4):
        b += raw[i:i + 3]
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(3)
        w.setframerate(SR)
        w.writeframes(bytes(b))
    print(f"wrote {path}  ({ints.shape[1] / SR:.3f} s)")


def main():
    print("rendering notes...")
    dry = build_dry()
    dry = saturate(dry, 1.7)

    # DRY version: EQ'd + chorus width only, tail wrapped, no time FX
    st_dry = chorus_stereo(dry)
    st_dry = master_eq(st_dry)
    write_wav24(os.path.join(OUT_DIR, "pluck_loop_130_Fmin_16bar_DRY.wav"),
                wrap_tail(st_dry))

    # FULL version
    print("applying fx chain...")
    st = chorus_stereo(dry)
    st = master_eq(st)
    st = pingpong_delay(st, wet=0.30)
    st = schroeder_reverb(st, wet=0.13)
    st = wrap_tail(st)
    st = sidechain_pump(st, depth=0.72)
    st = saturate(st, 1.25)
    write_wav24(os.path.join(OUT_DIR, "pluck_loop_130_Fmin_16bar_FULL.wav"), st)


if __name__ == "__main__":
    main()
