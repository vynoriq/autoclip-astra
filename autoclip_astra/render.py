"""Cut a moment into a vertical 9:16 clip: action-following crop, captions, one high-quality encode."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .captions import build_ass
from .media import VideoInfo, ffmpeg_bin, run, video_encoder_args
from .moments import FocusPoint, Moment
from .transcribe import Word

LADDER = [(2160, 3840), (1440, 2560), (1080, 1920)]
KEY_HZ = 2.0   # crop path keyframes per second (linear in between)


@dataclass
class CropPlan:
    cw: int            # crop width in source pixels
    ch: int            # crop height
    out_w: int
    out_h: int
    xs: np.ndarray     # crop left edge per keyframe
    ys: np.ndarray     # crop top edge per keyframe
    times: np.ndarray  # keyframe times relative to clip start

    @property
    def static(self) -> bool:
        return bool(np.ptp(self.xs) < 1 and np.ptp(self.ys) < 1)


def crop_box(src_w: int, src_h: int, zoom: float) -> tuple[int, int]:
    """Largest 9:16 box that fits, divided by zoom. Even numbers for yuv420p."""
    if src_w / src_h > 9 / 16:
        ch = src_h
        cw = src_h * 9 / 16
    else:
        cw = src_w
        ch = src_w * 16 / 9
    cw, ch = cw / zoom, ch / zoom
    return int(cw) // 2 * 2, int(ch) // 2 * 2


def output_size(ch: int) -> tuple[int, int]:
    """Keep the native detail: 2160x3840 or 1440x2560 when the crop can feed it (<=12% upscale), the crop's
    own size between standard sizes, and never below 1080x1920 (platform minimum for crisp playback)."""
    for w, h in LADDER[:2]:
        if ch >= h * 0.88:
            return w, h
    if ch > 1920:   # between standard sizes: keep the native pixels, no resampling loss
        return int(round(ch * 9 / 16 / 2)) * 2, ch // 2 * 2
    return LADDER[-1]


def smooth_path(times: np.ndarray, values: np.ndarray, deadzone: float, max_speed: float) -> np.ndarray:
    """Camera-operator smoothing: ignore small jitter, ease towards the target, cap the pan speed."""
    if len(values) == 0:
        return values
    out = np.empty_like(values, dtype=np.float64)
    cur = float(np.median(values[: max(1, len(values) // 6)]))
    prev_t = times[0]
    for i, (t, v) in enumerate(zip(times, values)):
        dt = max(1e-3, t - prev_t)
        prev_t = t
        err = v - cur
        if abs(err) > deadzone:
            step = 0.35 * (err - np.sign(err) * deadzone)
            step = float(np.clip(step, -max_speed * dt, max_speed * dt)) if i else step
            cur += step
        out[i] = cur
    # second pass backwards to remove lag
    back = out.copy()
    for i in range(len(back) - 2, -1, -1):
        back[i] = 0.6 * out[i] + 0.4 * back[i + 1]
    return back


def plan_crop(info: VideoInfo, moment: Moment, zoom: float) -> CropPlan:
    sw, sh = info.display_size
    cw, ch = crop_box(sw, sh, zoom)
    out_w, out_h = output_size(ch)
    times = np.arange(0, moment.duration + 1e-6, 1 / KEY_HZ)
    pts = sorted(moment.focus, key=lambda f: f.t) or [FocusPoint(moment.start, 0.5, 0.5)]
    ft = np.array([p.t - moment.start for p in pts])
    fx = np.array([p.x for p in pts])
    fy = np.array([p.y for p in pts])
    # average focus over each half-second so one noisy frame cannot swing the camera
    tx, ty = [], []
    for t in times:
        sel = (ft >= t - 0.75) & (ft <= t + 0.75)
        tx.append(np.median(fx[sel]) if sel.any() else np.interp(t, ft, fx))
        ty.append(np.median(fy[sel]) if sel.any() else np.interp(t, ft, fy))
    cx = smooth_path(times, np.array(tx) * sw, deadzone=cw * 0.10, max_speed=cw * 0.9)
    cy = smooth_path(times, np.array(ty) * sh, deadzone=ch * 0.10, max_speed=ch * 0.9)
    xs = np.clip(cx - cw / 2, 0, sw - cw)
    ys = np.clip(cy - ch / 2, 0, sh - ch)
    return CropPlan(cw, ch, out_w, out_h, np.round(xs, 1), np.round(ys, 1), times)


def _piecewise(times: np.ndarray, vals: np.ndarray) -> str:
    """ffmpeg expression for linear interpolation through (times, vals) - a flat sum, no nesting."""
    if len(vals) == 1 or np.ptp(vals) < 1:
        return f"{float(vals[0]):.1f}"
    terms = [f"{vals[0]:.1f}"]
    for i in range(1, len(vals)):
        dt = times[i] - times[i - 1]
        slope = (vals[i] - vals[i - 1]) / dt
        if abs(slope) < 1e-3:
            continue
        terms.append(f"{slope:+.3f}*clip(t-{times[i - 1]:.3f},0,{dt:.3f})")
    return "+".join(terms).replace("+-", "-").replace("++", "+")


def render_clip(info: VideoInfo, moment: Moment, out_path: Path, words: list[Word] | None,
                style: str = "gaming", zoom: float = 1.0, captions: bool = True, hook_overlay: bool = False,
                encoder: str = "auto", quality: int = 17) -> dict:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plan = plan_crop(info, moment, zoom)
    sw, sh = info.display_size

    vf = []
    if plan.cw < sw or plan.ch < sh:
        x = _piecewise(plan.times, plan.xs)
        y = _piecewise(plan.times, plan.ys)
        vf.append(f"crop=w={plan.cw}:h={plan.ch}:x='{x}':y='{y}':exact=1")
    if (plan.cw, plan.ch) != (plan.out_w, plan.out_h):
        vf.append(f"scale={plan.out_w}:{plan.out_h}:flags=lanczos")
    vf.append("setsar=1")

    ass_name = out_path.stem + ".ass"
    caption_words = words or []
    has_caps = False
    if captions or hook_overlay:
        ass = build_ass(caption_words if captions else [], moment.start, moment.end, plan.out_w, plan.out_h,
                        style, hook_title=moment.title if hook_overlay else "")
        has_caps = "Dialogue:" in ass
        if has_caps:
            (out_path.parent / ass_name).write_text(ass, encoding="utf-8")
            vf.append(f"ass={ass_name}")

    cmd = [
        ffmpeg_bin(), "-v", "error", "-nostdin", "-y",
        "-ss", f"{moment.start:.3f}", "-i", str(info.path.resolve()), "-t", f"{moment.duration:.3f}",
        "-map", "0:v:0", "-map", "0:a:0?",
        "-vf", ",".join(vf),
        *video_encoder_args(encoder, quality),
        "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
        "-movflags", "+faststart", out_path.name,
    ]
    run(cmd, cwd=out_path.parent)
    return {
        "width": plan.out_w, "height": plan.out_h, "crop": [plan.cw, plan.ch],
        "camera_moves": not plan.static, "captions": has_caps,
        "crop_path": [[round(float(t), 2), float(x), float(y)] for t, x, y in zip(plan.times, plan.xs, plan.ys)],
    }

