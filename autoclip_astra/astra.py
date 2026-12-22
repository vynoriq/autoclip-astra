"""GPT-6.3 Astra mode: the model watches and listens to the video and picks the moments.

Request shape follows the OpenAI video understanding guide (Responses API, `video_read` tool,
`input_video_reference` with an uploaded file, purpose `user_data`). See README "How it works".
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .media import VideoInfo, ffmpeg_bin, run
from .moments import FocusPoint, Moment, fmt_ts

MODEL = "gpt-6.3-astra"

# Prices per 1M tokens (USD), from the model page. Long-context rates apply to the whole request.
PRICE_STANDARD = {"input": 8.00, "cached": 0.40, "output": 40.00}
PRICE_LONG = {"input": 16.00, "cached": 0.80, "output": 60.00}
LONG_CONTEXT_THRESHOLD = 272_000

# From the guide: four 768x432 frames ~ 1,616 image tokens; audio ~ 20 tokens per second.
TOKENS_PER_FRAME = 404
AUDIO_TOKENS_PER_SEC = 20
PROMPT_TOKENS = 1_800
OUTPUT_TOKENS = {"low": 6_000, "medium": 12_000, "high": 24_000, "xhigh": 40_000, "max": 60_000}


@dataclass
class Segment:
    id: str
    start: float          # source seconds
    end: float
    path: Path | None = None
    file_id: str | None = None


@dataclass
class CostEstimate:
    requests: int
    input_tokens_low: int
    input_tokens_expected: int
    input_tokens_high: int
    output_tokens: int
    usd_low: float
    usd_expected: float
    usd_high: float
    long_context: bool
    strategy: str
    seconds_sent: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    def summary(self) -> str:
        tier = "long-context rate" if self.long_context else "standard rate"
        return (f"Astra will read ~{self.seconds_sent / 60:.1f} min of video in {self.requests} request(s), "
                f"{tier}. Estimated cost ${self.usd_expected:.2f} (range ${self.usd_low:.2f} to ${self.usd_high:.2f}).")


def _price(input_tokens: int, output_tokens: int) -> tuple[float, bool]:
    long = input_tokens > LONG_CONTEXT_THRESHOLD
    p = PRICE_LONG if long else PRICE_STANDARD
    return (input_tokens * p["input"] + output_tokens * p["output"]) / 1e6, long


def plan_segments(info: VideoInfo, strategy: str, chunk_minutes: float,
                  focus_windows: list[tuple[float, float]] | None = None) -> tuple[str, list[Segment]]:
    """full = whole video in chunks; focus = only offline-preselected windows (much cheaper on long videos)."""
    if strategy == "auto":
        strategy = "full" if info.duration <= 20 * 60 or not focus_windows else "focus"
    if strategy == "focus" and focus_windows:
        merged: list[list[float]] = []
        for s, e in sorted(focus_windows):
            s, e = max(0.0, s - 8), min(info.duration, e + 8)
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        # a merged window longer than one chunk is split so no request crosses the long-context line
        limit = max(60.0, chunk_minutes * 60)
        pieces: list[tuple[float, float]] = []
        for s, e in merged:
            n = max(1, math.ceil((e - s) / limit))
            step = (e - s) / n
            pieces += [(s + k * step, s + (k + 1) * step) for k in range(n)]
        return "focus", [Segment(f"S{i + 1}", s, e) for i, (s, e) in enumerate(pieces)]
    chunk = max(60.0, chunk_minutes * 60)
    n = max(1, math.ceil(info.duration / chunk))
    step = info.duration / n
    segs = [Segment(f"S{i + 1}", max(0.0, i * step - (5 if i else 0)), min(info.duration, (i + 1) * step))
            for i in range(n)]
    return "full", segs


def group_segments(segments: list[Segment], strategy: str, chunk_minutes: float) -> list[list[Segment]]:
    """full: one request per chunk. focus: pack windows into as few requests as fit one chunk's budget."""
    if strategy != "focus":
        return [[s] for s in segments]
    budget = max(60.0, chunk_minutes * 60)
    groups: list[list[Segment]] = [[]]
    used = 0.0
    for s in segments:
        d = s.end - s.start
        if groups[-1] and used + d > budget:
            groups.append([])
            used = 0.0
        groups[-1].append(s)
        used += d
    return groups


def estimate_cost(segments: list[Segment], scan_fps: float = 1.0, effort: str = "medium",
                  strategy: str = "full", chunk_minutes: float | None = None) -> CostEstimate:
    """Astra decides how many frames it reads, so this is a range, not a promise."""
    seconds = sum(s.end - s.start for s in segments)
    chunk_minutes = chunk_minutes or chunk_minutes_for_standard_rate(scan_fps)
    groups = [sum(s.end - s.start for s in g) for g in group_segments(segments, strategy, chunk_minutes)]

    def tokens(sec: float, fps: float, reread: float) -> int:
        return int(sec * (fps * TOKENS_PER_FRAME + AUDIO_TOKENS_PER_SEC) * reread + PROMPT_TOKENS)

    out_tok = OUTPUT_TOKENS.get(effort, OUTPUT_TOKENS["medium"])
    totals = {"low": [0, 0.0], "exp": [0, 0.0], "high": [0, 0.0]}
    long_any = False
    for g in groups:
        for key, fps, rr in (("low", scan_fps * 0.5, 1.0), ("exp", scan_fps, 1.25), ("high", scan_fps * 2, 1.6)):
            t = tokens(g, fps, rr)
            usd, long = _price(t, out_tok if key != "high" else int(out_tok * 1.5))
            totals[key][0] += t
            totals[key][1] += usd
            if key == "exp":
                long_any = long_any or long
    return CostEstimate(
        requests=len(groups),
        input_tokens_low=totals["low"][0], input_tokens_expected=totals["exp"][0],
        input_tokens_high=totals["high"][0], output_tokens=out_tok * len(groups),
        usd_low=round(totals["low"][1], 2), usd_expected=round(totals["exp"][1], 2),
        usd_high=round(totals["high"][1], 2), long_context=long_any, strategy=strategy,
        seconds_sent=round(seconds, 1),
    )


def chunk_minutes_for_standard_rate(scan_fps: float = 1.0) -> float:
    """Largest chunk that should stay under the 272K long-context threshold at the expected read rate."""
    per_sec = (scan_fps * TOKENS_PER_FRAME + AUDIO_TOKENS_PER_SEC) * 1.25
    return max(1.0, round((LONG_CONTEXT_THRESHOLD * 0.9 - PROMPT_TOKENS) / per_sec / 60, 1))


def make_proxy(src: Path, seg: Segment, out: Path, long_side: int = 960) -> Path:
    """Small upload copy: 960px long side, 15 fps, mono AAC. Astra still hears tone and sees action."""
    run([
        ffmpeg_bin(), "-v", "error", "-nostdin", "-y", "-ss", f"{seg.start:.3f}", "-i", str(src),
        "-t", f"{seg.end - seg.start:.3f}",
        "-vf", f"scale='if(gt(iw,ih),{long_side},-2)':'if(gt(iw,ih),-2,{long_side})',fps=15",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ac", "1", "-b:a", "64k", "-movflags", "+faststart", str(out),
    ])
    return out


MOMENT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["moments"],
    "properties": {
        "moments": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["segment_id", "start_seconds", "end_seconds", "score", "title",
                             "hook_line", "why", "focus", "speech"],
                "properties": {
                    "segment_id": {"type": "string"},
                    "start_seconds": {"type": "number"},
                    "end_seconds": {"type": "number"},
                    "score": {"type": "number", "description": "0-100 viral potential"},
                    "title": {"type": "string", "description": "Hook title, max 8 words"},
                    "hook_line": {"type": "string", "description": "First line the viewer hears or sees"},
                    "why": {"type": "array", "items": {"type": "string"}},
                    "focus": {
                        "type": "array",
                        "description": "Where the action is, for a 9:16 crop. Times relative to the segment.",
                        "items": {
                            "type": "object", "additionalProperties": False,
                            "required": ["t", "x", "y"],
                            "properties": {"t": {"type": "number"}, "x": {"type": "number"},
                                           "y": {"type": "number"}},
                        },
                    },
                    "speech": {
                        "type": "array",
                        "description": "Spoken lines inside the moment. Times relative to the segment.",
                        "items": {
                            "type": "object", "additionalProperties": False,
                            "required": ["start", "end", "text"],
                            "properties": {"start": {"type": "number"}, "end": {"type": "number"},
                                           "text": {"type": "string"}},
                        },
                    },
                },
            },
        }
    },
}

STYLE_BRIEF = {
    "gaming": "gameplay: clutch plays, fails, chaos, physics glitches, funny reactions, big payoffs",
    "podcast": "conversation: strong opinions, laughs, surprising stories, quotable lines, heated moments",
    "vlog": "vlog: surprises, reactions, beautiful or chaotic moments, quotable lines",
}


def build_prompt(segments: list[Segment], n_clips: int, min_len: float, max_len: float, style: str,
                 offline_hints: list[Moment] | None = None) -> str:
    lines = [
        f"You are a short-form video editor. Find the {n_clips} best moments to post as vertical "
        f"9:16 Shorts/Reels/TikToks from this {STYLE_BRIEF.get(style, STYLE_BRIEF['gaming'])}.",
        "Watch the frames AND listen to the audio: tone of voice, laughter, screams, impacts, music drops, "
        "silence before a payoff. Do not judge from speech alone.",
        "Scan the whole video at about 1 frame per second first. Re-read only promising parts at a higher "
        "frame rate. Avoid reading the same span twice without reason (every read is billed).",
        f"Each moment must be {min_len:.0f}-{max_len:.0f} seconds, start with a hook in the first 2 seconds, "
        "include the setup the viewer needs, and end right after the payoff (no dead air). Moments must not overlap.",
        "For each moment give: segment_id, start_seconds and end_seconds RELATIVE TO THAT SEGMENT, score 0-100, "
        "a hook title (max 8 words, no emoji, no hashtags), the hook_line, 2-4 concrete reasons in `why` "
        "(say what is seen and heard, with times), `focus` points every ~1 s (x,y in 0..1 = where the action is "
        "in the frame, for cropping), and `speech` lines with times (empty if nobody talks).",
        "The video references are:",
    ]
    for s in segments:
        lines.append(f"- {s.id}: source {fmt_ts(s.start)} to {fmt_ts(s.end)} ({s.end - s.start:.0f} s long)")
    if offline_hints:
        lines.append("A cheap local signal pass flagged these source times (hints only, use your own judgement):")
        for m in offline_hints[:12]:
            lines.append(f"- {fmt_ts(m.start)}-{fmt_ts(m.end)} score {m.score:.0f}")
    return "\n".join(lines)


def get_client(api_key: str):
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Astra mode needs the openai package: pip install 'autoclip-astra[astra]'") from exc
    return OpenAI(api_key=api_key)


def parse_moments(payload: dict, segments: list[Segment], duration: float,
                  min_len: float, max_len: float) -> list[Moment]:
    by_id = {s.id: s for s in segments}
    out: list[Moment] = []
    for m in payload.get("moments", []):
        seg = by_id.get(str(m.get("segment_id")), segments[0])
        s = seg.start + float(m["start_seconds"])
        e = seg.start + float(m["end_seconds"])
        s, e = max(0.0, s), min(duration, e)
        if e - s < min_len * 0.6:
            continue
        if e - s > max_len * 1.15:
            e = s + max_len
        focus = [FocusPoint(seg.start + float(f["t"]), min(1, max(0, float(f["x"]))), min(1, max(0, float(f["y"]))))
                 for f in m.get("focus", [])]
        speech = [{"start": seg.start + float(x["start"]), "end": seg.start + float(x["end"]), "text": str(x["text"])}
                  for x in m.get("speech", []) if str(x.get("text", "")).strip()]
        out.append(Moment(s, e, float(m.get("score", 0)), str(m.get("title", "")).strip() or "Watch this",
                          [str(w) for w in m.get("why", [])], source="astra",
                          hook_line=str(m.get("hook_line", "")), focus=focus, speech=speech))
    out.sort(key=lambda x: x.score, reverse=True)
    kept: list[Moment] = []
    for m in out:
        if all(m.end <= k.start or m.start >= k.end for k in kept):
            kept.append(m)
    return kept


def pick_with_astra(client, info: VideoInfo, workdir: Path, n_clips: int, min_len: float, max_len: float,
                    style: str, strategy: str = "auto", effort: str = "medium",
                    offline_hints: list[Moment] | None = None, chunk_minutes: float | None = None,
                    keep_uploads: bool = False, progress=None) -> tuple[list[Moment], dict]:
    chunk_minutes = chunk_minutes or chunk_minutes_for_standard_rate()
    windows = [(m.start, m.end) for m in (offline_hints or [])]
    strategy, segments = plan_segments(info, strategy, chunk_minutes, windows)
    workdir.mkdir(parents=True, exist_ok=True)
    usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0, "response_ids": []}

    for i, seg in enumerate(segments):
        if progress:
            progress(f"Preparing upload copy {i + 1}/{len(segments)}", 0.25 + 0.1 * i / len(segments))
        seg.path = make_proxy(info.path, seg, workdir / f"astra_{seg.id}.mp4")
        with open(seg.path, "rb") as fh:
            seg.file_id = client.files.create(file=fh, purpose="user_data").id

    # focus = one request with every window; full = one request per chunk (keeps each under 272K tokens)
    groups = group_segments(segments, strategy, chunk_minutes)
    collected: list[Moment] = []
    try:
        for gi, group in enumerate(groups):
            if progress:
                progress(f"Astra is watching and listening ({gi + 1}/{len(groups)})", 0.4 + 0.3 * gi / len(groups))
            want = n_clips if len(groups) == 1 else max(2, math.ceil(n_clips * 1.5 / len(groups)))
            content = [{"type": "input_video_reference", "execution": "server", "file_id": s.file_id} for s in group]
            content.append({"type": "input_text",
                            "text": build_prompt(group, want, min_len, max_len, style, offline_hints)})
            resp = client.responses.create(
                model=MODEL,
                tools=[{"type": "video_read", "execution": "server"}],
                reasoning={"effort": effort},
                input=[{"role": "user", "content": content}],
                text={"format": {"type": "json_schema", "name": "clip_moments", "schema": MOMENT_SCHEMA,
                                 "strict": True}},
            )
            u = getattr(resp, "usage", None)
            if u is not None:
                usage["input_tokens"] += int(getattr(u, "input_tokens", 0) or 0)
                usage["output_tokens"] += int(getattr(u, "output_tokens", 0) or 0)
            usage["requests"] += 1
            usage["response_ids"].append(getattr(resp, "id", ""))
            payload = json.loads(resp.output_text)
            collected += parse_moments(payload, group, info.duration, min_len, max_len)
    finally:
        if not keep_uploads:
            for s in segments:
                if s.file_id:
                    try:
                        client.files.delete(s.file_id)
                    except Exception:
                        pass

    collected.sort(key=lambda m: m.score, reverse=True)
    final: list[Moment] = []
    for m in collected:
        if all(m.end <= k.start or m.start >= k.end for k in final):
            final.append(m)
        if len(final) >= n_clips:
            break
    cost, long = 0.0, False
    if usage["requests"]:
        per_in = usage["input_tokens"] / usage["requests"]
        per_out = usage["output_tokens"] / usage["requests"]
        one, long = _price(int(per_in), int(per_out))
        cost = one * usage["requests"]
    usage["usd_actual"] = round(cost, 4)
    usage["long_context"] = long
    usage["strategy"] = strategy
    return final, usage
