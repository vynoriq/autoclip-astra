"""End-to-end: probe -> listen/watch locally -> (optional) Astra picks -> cut 9:16 clips -> report."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import __version__, astra, config
from .analysis import Signals, analyze
from .captions import words_from_lines
from .media import VideoInfo, encoder_name, extract_frame, probe
from .moments import FocusPoint, Moment, fmt_ts, pick_offline
from .render import render_clip
from .report import timeline_svg, write_markdown
from .transcribe import Word, transcribe, whisper_available

Progress = Callable[[str, float], None]


def jsonable(o):
    """json.dumps default= hook for numpy scalars/arrays and paths."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


class NeedsConfirmation(Exception):
    def __init__(self, estimate: astra.CostEstimate):
        super().__init__(estimate.summary())
        self.estimate = estimate


@dataclass
class Options:
    clips: int = 5
    min_len: float = 30.0
    max_len: float = 60.0
    style: str = "gaming"
    mode: str = "auto"                 # auto | astra | offline
    out_dir: Path = Path("autoclip_output")
    captions: bool = True
    hook_overlay: bool = False
    whisper: bool = True
    whisper_model: str = "small"
    language: str | None = None
    zoom: float = 1.0
    encoder: str = "auto"              # auto | nvenc | x264
    quality: int = 17
    strategy: str = "auto"             # auto | full | focus
    effort: str = "medium"
    scan_fps: float = 1.0
    yes: bool = False                  # cost confirmed
    max_cost: float | None = None
    estimate_only: bool = False
    api_key: str | None = None
    client: object | None = None       # injected OpenAI client (tests)
    extra: dict = field(default_factory=dict)


def parse_length(text: str) -> tuple[float, float]:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:-\s*(\d+(?:\.\d+)?))?\s*", text)
    if not m:
        raise ValueError("length must look like 30-60 or 45")
    a = float(m.group(1))
    b = float(m.group(2) or a)
    if a <= 0 or b < a:
        raise ValueError("length range must be positive, min <= max")
    return a, b


def slug(text: str, n: int = 40) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return s[:n].strip("-") or "clip"


_SIGNAL_CACHE: dict[tuple, Signals] = {}


def _signals(info: VideoInfo, say: Progress) -> Signals:
    """Analysis is cached per file so a confirmed Astra run does not decode twice."""
    st = info.path.stat()
    key = (str(info.path.resolve()), st.st_size, int(st.st_mtime))
    if key not in _SIGNAL_CACHE:
        if len(_SIGNAL_CACHE) > 8:
            _SIGNAL_CACHE.clear()
        _SIGNAL_CACHE[key] = analyze(info, progress=say)
    return _SIGNAL_CACHE[key]


def _fill_focus(m: Moment, sig: Signals) -> None:
    if m.focus:
        return
    m.focus = [FocusPoint(float(t), float(sig.focus_x[sig.index(t)]), float(sig.focus_y[sig.index(t)]))
               for t in np.arange(m.start, m.end, sig.hop)]


def resolve_mode(opts: Options) -> tuple[str, str | None]:
    key = opts.api_key or config.api_key()
    if opts.mode == "offline":
        return "offline", None
    if opts.mode == "astra":
        if not key and opts.client is None:
            raise RuntimeError("Astra mode needs OPENAI_API_KEY (or save a key in `autoclip ui` settings).")
        return "astra", key
    return ("astra", key) if (key or opts.client is not None) else ("offline", None)


def run(input_path: str | Path, opts: Options, progress: Progress | None = None) -> dict:
    t0 = time.time()
    say = progress or (lambda msg, frac: None)
    info: VideoInfo = probe(input_path)
    mode, key = resolve_mode(opts)
    min_len = min(opts.min_len, max(3.0, info.duration))
    max_len = min(opts.max_len, max(min_len, info.duration))

    out = Path(opts.out_dir) / slug(info.path.stem, 60)
    work = out / "work"
    clips_dir = out / "clips"
    for d in (work, clips_dir):
        d.mkdir(parents=True, exist_ok=True)
    # clear clips from an earlier run of the same video (only files this tool names)
    for old in clips_dir.glob("[0-9][0-9]_*"):
        if old.suffix in (".mp4", ".ass", ".jpg"):
            old.unlink(missing_ok=True)

    say("Watching and listening locally", 0.02)
    sig = _signals(info, say)

    words: list[Word] = []
    if opts.whisper and info.has_audio and whisper_available():
        say("Transcribing speech locally", 0.15)
        words = transcribe(info.path, config.HOME / "cache", opts.whisper_model, opts.language,
                           progress=lambda m, f: say(m, 0.15 + 0.08 * f))

    say("Scoring moments", 0.24)
    offline_moments, curve = pick_offline(sig, words, opts.clips if mode == "offline" else opts.clips * 3,
                                          min_len, max_len, opts.style)
    usage: dict = {}
    estimate = None
    moments = offline_moments

    if mode == "astra":
        client = opts.client or astra.get_client(key)  # type: ignore[arg-type]
        chunk = astra.chunk_minutes_for_standard_rate(opts.scan_fps)
        strategy, segs = astra.plan_segments(info, opts.strategy, chunk, [(m.start, m.end) for m in offline_moments])
        estimate = astra.estimate_cost(segs, opts.scan_fps, opts.effort, strategy=strategy, chunk_minutes=chunk)
        say(estimate.summary(), 0.25)
        if opts.estimate_only:
            return {"estimate": estimate.to_dict(), "video": info.to_dict(), "mode": mode}
        if opts.max_cost is not None and estimate.usd_expected > opts.max_cost:
            raise RuntimeError(f"Estimated ${estimate.usd_expected:.2f} is above --max-cost ${opts.max_cost:.2f}. "
                               "Try --strategy focus, fewer --clips, or --effort low.")
        if not opts.yes:
            raise NeedsConfirmation(estimate)
        moments, usage = astra.pick_with_astra(
            client, info, work, opts.clips, min_len, max_len, opts.style, strategy=opts.strategy,
            effort=opts.effort, offline_hints=offline_moments, chunk_minutes=chunk, progress=say)
        if not moments:
            say("Astra returned no usable moments; falling back to local picks", 0.7)
            moments = offline_moments[: opts.clips]
            mode = "offline (Astra returned nothing)"
    moments = moments[: opts.clips]

    results = []
    enc = encoder_name(opts.encoder)
    for i, m in enumerate(moments):
        say(f"Cutting clip {i + 1}/{len(moments)} with {enc}", 0.72 + 0.25 * i / max(1, len(moments)))
        _fill_focus(m, sig)
        cap_words = words
        if not cap_words and m.speech:
            cap_words = words_from_lines(m.speech)
        name = f"{i + 1:02d}_{slug(m.title)}.mp4"
        r = render_clip(info, m, clips_dir / name, cap_words, opts.style, opts.zoom, opts.captions,
                        opts.hook_overlay, opts.encoder, opts.quality)
        thumb = clips_dir / f"{i + 1:02d}_thumb.jpg"
        peak = m.signals.get("peak_time", m.start + m.duration * 0.35)
        try:
            extract_frame(clips_dir / name, max(0.0, min(m.duration - 0.1, peak - m.start)), thumb, width=540)
        except Exception:
            thumb = None
        d = m.to_dict()
        d.pop("focus", None)
        d.update({
            "rank": i + 1, "file": f"clips/{name}", "thumbnail": f"clips/{thumb.name}" if thumb else None,
            "start_ts": fmt_ts(m.start), "end_ts": fmt_ts(m.end), "render": r,
        })
        results.append(d)

    curve_list = sig.to_curve(curve, 1.0)
    report = {
        "tool": "AutoClip Astra", "version": __version__, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode, "model": astra.MODEL if mode == "astra" else None, "style": opts.style,
        "video": info.to_dict(), "length_range": [min_len, max_len], "encoder": enc,
        "transcript_words": len(words), "estimate": estimate.to_dict() if estimate else None,
        "usage": usage or None, "clips": results, "interest_curve_1hz": curve_list,
        "seconds_taken": round(time.time() - t0, 1),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, default=jsonable), encoding="utf-8")
    (out / "timeline.svg").write_text(timeline_svg(curve_list, results, info.duration), encoding="utf-8")
    write_markdown(report, out / "report.md")
    say("Done", 1.0)
    report = json.loads(json.dumps(report, default=jsonable))
    report["out_dir"] = str(out)
    return report
