"""Offline signal extraction: audio loudness, impacts, laughter-like bursts, motion, scene cuts.

Everything here runs locally with ffmpeg + numpy. No network, no key.
All signals share one time grid with step HOP seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .media import VideoInfo, decode_audio, decode_gray_frames

HOP = 0.25          # seconds per grid step
AUDIO_SR = 16000
VIDEO_FPS = 4.0     # analysis frame rate (== 1 / HOP)


@dataclass
class Signals:
    hop: float
    duration: float
    loud_db: np.ndarray            # short-term loudness in dBFS
    excitement: np.ndarray         # loudness above local baseline, 0..1
    impact: np.ndarray             # sudden broadband onsets (crashes, hits, explosions), 0..1
    laughter: np.ndarray           # rhythmic 3.5-7 Hz voiced bursts (laughter-like), 0..1
    motion: np.ndarray             # mean frame difference, 0..1
    scene_cut: np.ndarray          # 1 where a hard cut was detected
    focus_x: np.ndarray            # motion centroid, 0..1 of frame width
    focus_y: np.ndarray            # motion centroid, 0..1 of frame height
    silence: np.ndarray            # True where audio is near-silent
    extras: dict = field(default_factory=dict)

    @property
    def times(self) -> np.ndarray:
        return np.arange(len(self.loud_db)) * self.hop

    def index(self, t: float) -> int:
        return int(np.clip(round(t / self.hop), 0, len(self.loud_db) - 1))

    def to_curve(self, interest: np.ndarray, step: float = 1.0) -> list[float]:
        k = max(1, int(round(step / self.hop)))
        n = len(interest) // k
        if n == 0:
            return [round(float(interest.mean()), 3)] if len(interest) else []
        return [round(float(v), 3) for v in interest[: n * k].reshape(n, k).max(axis=1)]


def _norm(x: np.ndarray, lo_pct: float = 50, hi_pct: float = 99) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = np.percentile(x, lo_pct), np.percentile(x, hi_pct)
    if hi - lo < 1e-9:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0, 1).astype(np.float32)


def _rolling_median(x: np.ndarray, win: int) -> np.ndarray:
    """Cheap rolling median via strided blocks + interpolation (good enough for a baseline)."""
    if len(x) == 0:
        return x
    block = max(1, win // 4)
    n = int(np.ceil(len(x) / block))
    pad = np.pad(x, (0, n * block - len(x)), mode="edge")
    meds = np.median(pad.reshape(n, block), axis=1)
    k = max(1, win // block)
    smooth = np.array([np.median(meds[max(0, i - k // 2): i + k // 2 + 1]) for i in range(n)])
    centers = np.arange(n) * block + block / 2
    return np.interp(np.arange(len(x)), centers, smooth)


def _smooth(x: np.ndarray, width: int) -> np.ndarray:
    if width <= 1 or len(x) == 0:
        return x.astype(np.float32)
    kernel = np.hanning(width + 2)[1:-1]
    kernel /= kernel.sum()
    return np.convolve(x, kernel, mode="same").astype(np.float32)


def audio_signals(audio: np.ndarray, n_steps: int, sr: int = AUDIO_SR, hop: float = HOP) -> dict:
    step = int(sr * hop)
    need = n_steps * step
    if len(audio) < need:
        audio = np.pad(audio, (0, need - len(audio)))
    frames = audio[:need].reshape(n_steps, step)

    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    loud_db = 20 * np.log10(rms + 1e-9)

    # excitement: loudness above a ~30 s rolling baseline
    base = _rolling_median(loud_db, int(30 / hop))
    rise = np.clip(loud_db - base, 0, None)
    excitement = _smooth(np.clip(rise / 12.0, 0, 1), 3)

    # impact: positive spectral flux on 4 bands, in short 32 ms frames, max-pooled to the grid
    sub = 512
    n_sub = len(audio) // sub
    spec = np.abs(np.fft.rfft(audio[: n_sub * sub].reshape(n_sub, sub) * np.hanning(sub), axis=1))
    spec = np.log1p(spec * 10)
    flux = np.clip(np.diff(spec, axis=0, prepend=spec[:1]), 0, None).sum(axis=1)
    per = step / sub
    impact_raw = np.zeros(n_steps, dtype=np.float32)
    for i in range(n_steps):
        a, b = int(i * per), int((i + 1) * per)
        if b > a and a < len(flux):
            impact_raw[i] = flux[a:b].max()
    impact = _norm(impact_raw, 70, 99.5)

    # laughter-like: voiced-band (300-3000 Hz) envelope modulated at 3.5-7 Hz
    freqs = np.fft.rfftfreq(sub, 1 / sr)
    band = (freqs >= 300) & (freqs <= 3000)
    env = spec[:, band].mean(axis=1) if n_sub else np.zeros(0)
    env_rate = sr / sub  # ~31 Hz envelope
    win = 32             # ~1 s
    laughter_raw = np.zeros(n_steps, dtype=np.float32)
    if len(env) > win:
        mf = np.fft.rfftfreq(win, 1 / env_rate)
        mband = (mf >= 3.5) & (mf <= 7.0)
        hann = np.hanning(win)
        for i in range(n_steps):
            c = int((i + 0.5) * per)
            a = max(0, c - win // 2)
            seg = env[a: a + win]
            if len(seg) < win:
                continue
            seg = seg - seg.mean()
            p = np.abs(np.fft.rfft(seg * hann)) ** 2
            tot = p[1:].sum() + 1e-9
            laughter_raw[i] = (p[mband].sum() / tot) * np.clip(seg.std() * 4, 0, 1)
    laughter = _smooth(_norm(laughter_raw, 80, 99.5), 3)

    silence = loud_db < max(-50.0, np.percentile(loud_db, 10) + 3)
    return {"loud_db": loud_db.astype(np.float32), "excitement": excitement, "impact": impact,
            "laughter": laughter, "silence": silence}


def video_signals(frames: np.ndarray, n_steps: int) -> dict:
    n = len(frames)
    f = frames.astype(np.float32)
    diff = np.zeros_like(f)
    if n > 1:
        diff[1:] = np.abs(f[1:] - f[:-1])
    mean_diff = diff.reshape(n, -1).mean(axis=1) if n else np.zeros(0)

    # hard cuts: big jump vs neighbours AND histogram change
    cut = np.zeros(n, dtype=np.float32)
    if n > 2:
        hist = np.stack([np.histogram(fr, bins=32, range=(0, 255))[0] for fr in frames]).astype(np.float32)
        hist /= hist.sum(axis=1, keepdims=True) + 1e-9
        hdiff = np.zeros(n)
        hdiff[1:] = 0.5 * np.abs(hist[1:] - hist[:-1]).sum(axis=1)
        local = np.array([np.median(mean_diff[max(0, i - 8): i + 8]) for i in range(n)])
        cut = ((mean_diff > np.maximum(25, local * 3)) & (hdiff > 0.25)).astype(np.float32)

    # motion centroid (where things change) -> focus for the vertical crop
    h, w = frames.shape[1:] if n else (1, 1)
    xs = (np.arange(w) + 0.5) / w
    ys = (np.arange(h) + 0.5) / h
    fx = np.full(n, 0.5, dtype=np.float32)
    fy = np.full(n, 0.5, dtype=np.float32)
    for i in range(n):
        d = diff[i]
        if cut[i] or d.mean() < 1.0:
            continue
        d = np.where(d > np.percentile(d, 80), d, 0)
        tot = d.sum()
        if tot <= 0:
            continue
        fx[i] = float((d.sum(axis=0) * xs).sum() / tot)
        fy[i] = float((d.sum(axis=1) * ys).sum() / tot)

    motion = _norm(np.where(cut > 0, np.median(mean_diff) if n else 0, mean_diff), 30, 99)

    def fit(x, fill):
        if len(x) >= n_steps:
            return x[:n_steps]
        return np.concatenate([x, np.full(n_steps - len(x), fill, dtype=np.float32)])

    return {"motion": fit(motion, 0.0), "scene_cut": fit(cut, 0.0),
            "focus_x": fit(fx, 0.5), "focus_y": fit(fy, 0.5)}


def analyze(info: VideoInfo, progress=None) -> Signals:
    n_steps = max(1, int(np.ceil(info.duration / HOP)))
    if progress:
        progress("Listening: decoding audio", 0.05)
    if info.has_audio:
        audio = decode_audio(info.path, AUDIO_SR)
        a = audio_signals(audio, n_steps)
    else:
        z = np.zeros(n_steps, dtype=np.float32)
        a = {"loud_db": z - 90, "excitement": z, "impact": z, "laughter": z,
             "silence": np.ones(n_steps, dtype=bool)}
    if progress:
        progress("Watching: motion and scene cuts", 0.12)
    frames, _, _ = decode_gray_frames(info.path, fps=1 / HOP, width=160)
    v = video_signals(frames, n_steps)
    return Signals(hop=HOP, duration=info.duration, **a, **v)
