"""Moment model + the offline picker (signals + optional transcript)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import numpy as np

from .analysis import Signals
from .transcribe import Word, text_in, words_in

STYLE_WEIGHTS = {
    #           excitement impact laughter motion cuts speech
    "gaming":  (0.26, 0.26, 0.10, 0.22, 0.06, 0.10),
    "podcast": (0.24, 0.06, 0.30, 0.04, 0.02, 0.34),
    "vlog":    (0.22, 0.14, 0.18, 0.16, 0.10, 0.20),
}

HOOK_WORDS = re.compile(
    r"\b(no way|oh my god|omg|what|wait|bro|insane|crazy|never|secret|wrong|why|how|stop|look|"
    r"watch|holy|unbelievable|nobody|everyone|biggest|worst|best|actually|truth|mistake)\b",
    re.I,
)


@dataclass
class FocusPoint:
    t: float      # seconds, relative to the source
    x: float      # 0..1 of frame width
    y: float      # 0..1 of frame height


@dataclass
class Moment:
    start: float
    end: float
    score: float                     # 0..100
    title: str
    why: list[str]
    source: str = "offline"          # "offline" | "astra"
    hook_line: str = ""              # first words the viewer hears/reads
    focus: list[FocusPoint] = field(default_factory=list)
    speech: list[dict] = field(default_factory=list)   # [{start,end,text}] from Astra, source times
    signals: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        d = asdict(self)
        d["duration"] = round(self.duration, 2)
        d["start"], d["end"], d["score"] = round(self.start, 2), round(self.end, 2), round(self.score, 1)
        return d


def fmt_ts(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    frac = int(round((t - int(t)) * 10)) % 10
    return f"{h:d}:{m:02d}:{s:02d}.{frac}" if h else f"{m:02d}:{s:02d}.{frac}"


def speech_signal(words: list[Word], n: int, hop: float) -> np.ndarray:
    """Speech density + hook-word bonus on the signal grid."""
    sig = np.zeros(n, dtype=np.float32)
    for w in words:
        a, b = int(w.start / hop), int(np.ceil(w.end / hop))
        bonus = 1.0
        if HOOK_WORDS.search(w.text):
            bonus = 3.0
        if w.text.endswith(("!", "?")):
            bonus += 1.0
        sig[max(0, a): min(n, b + 1)] += 0.25 * bonus
    if sig.max() > 0:
        sig = np.clip(sig / np.percentile(sig[sig > 0], 95), 0, 1)
    return sig


def interest_curve(sig: Signals, words: list[Word], style: str) -> tuple[np.ndarray, dict]:
    we, wi, wl, wm, wc, ws = STYLE_WEIGHTS.get(style, STYLE_WEIGHTS["gaming"])
    n = len(sig.loud_db)
    cuts = np.convolve(sig.scene_cut, np.ones(int(4 / sig.hop)), mode="same")
    cuts = np.clip(cuts / 3.0, 0, 1)
    speech = speech_signal(words, n, sig.hop) if words else np.zeros(n, dtype=np.float32)
    if not words:  # redistribute the speech weight
        total = we + wi + wl + wm + wc
        we, wi, wl, wm, wc = (w / total for w in (we, wi, wl, wm, wc))
        ws = 0.0
    parts = {
        "excitement": we * sig.excitement, "impact": wi * sig.impact, "laughter": wl * sig.laughter,
        "motion": wm * sig.motion, "cuts": wc * cuts, "speech": ws * speech,
    }
    curve = sum(parts.values())
    k = np.hanning(int(2.0 / sig.hop) + 2)[1:-1]
    curve = np.convolve(curve, k / k.sum(), mode="same").astype(np.float32)
    return curve, parts


def _peaks(curve: np.ndarray, min_gap: int) -> list[int]:
    order = np.argsort(curve)[::-1]
    taken: list[int] = []
    for i in order:
        if curve[i] <= 0:
            break
        if all(abs(i - j) >= min_gap for j in taken):
            taken.append(int(i))
        if len(taken) >= 200:
            break
    return taken


def _snap(t: float, candidates: list[float], window: float, prefer: str) -> float:
    best = None
    for c in candidates:
        d = c - t
        if abs(d) > window:
            continue
        cost = abs(d) + (0.4 if (prefer == "before" and d > 0) or (prefer == "after" and d < 0) else 0)
        if best is None or cost < best[0]:
            best = (cost, c)
    return best[1] if best else t


def boundaries(sig: Signals, words: list[Word]) -> tuple[list[float], list[float]]:
    """Good places to start (cuts, after silence, sentence starts) and end (sentence ends, silence)."""
    t = sig.times
    starts = [float(x) for x in t[sig.scene_cut > 0]]
    ends = list(starts)
    sil = sig.silence.astype(np.int8)
    edges = np.diff(sil, prepend=sil[:1])
    starts += [float(x) for x in t[edges == -1]]       # sound begins
    ends += [float(x) for x in t[edges == 1]]          # sound stops
    for i, w in enumerate(words):
        if i == 0 or w.start - words[i - 1].end > 0.5 or words[i - 1].text.endswith((".", "!", "?")):
            starts.append(max(0.0, w.start - 0.15))
        if w.text.endswith((".", "!", "?")) or (i + 1 < len(words) and words[i + 1].start - w.end > 0.6):
            ends.append(w.end + 0.25)
    return sorted(set(starts)), sorted(set(ends))


def _reasons(sig: Signals, parts: dict, a: int, b: int, peak: int, words: list[Word], style: str) -> tuple[list[str], dict]:
    why: list[str] = []
    seg = slice(a, b)
    contrib = {k: float(v[seg].mean()) for k, v in parts.items()}
    top = sorted(contrib.items(), key=lambda kv: kv[1], reverse=True)
    peak_t = fmt_ts(peak * sig.hop)
    base = float(np.median(sig.loud_db))
    jump = float(sig.loud_db[seg].max() - base)
    for name, val in top[:3]:
        if val <= 0.01:
            continue
        if name == "excitement" and jump > 4:
            why.append(f"Volume jumps {jump:.0f} dB above the video's normal level around {peak_t}.")
        elif name == "impact":
            n_hits = int((sig.impact[seg] > 0.6).sum())
            why.append(f"{max(n_hits, 1)} sharp audio hit(s): crash, shot or slam energy.")
        elif name == "laughter":
            why.append("Rhythmic voiced bursts that look like laughter or a crowd reaction.")
        elif name == "motion":
            why.append("Heavy on-screen movement: the action is happening, not a menu or a pause.")
        elif name == "cuts":
            n_cuts = int(sig.scene_cut[seg].sum())
            why.append(f"{n_cuts} quick cuts in a short span: fast pacing.")
        elif name == "speech":
            hooks = sorted({m.group(0).lower() for w in words_in(words, a * sig.hop, b * sig.hop)
                            for m in [HOOK_WORDS.search(w.text)] if m})
            if hooks:
                why.append("Spoken hook words: " + ", ".join(f'"{h}"' for h in hooks[:4]) + ".")
            else:
                why.append("Dense, energetic talking with no dead air.")
    lead = (peak - a) * sig.hop
    if lead < 2.5:
        why.append(f"Opens right on the action (peak {lead:.1f} s in): no slow intro to swipe past.")
    else:
        why.append(f"Peak lands {lead:.0f} s in: enough setup, payoff before viewers swipe.")
    stats = {k: round(v, 3) for k, v in contrib.items()}
    stats["peak_time"] = round(peak * sig.hop, 2)
    stats["loudness_jump_db"] = round(jump, 1)
    return why, stats


TEMPLATES = {
    "gaming": {
        "impact": ["That escalated fast", "Nobody expected this ending", "This went wrong so fast"],
        "excitement": ["Wait for the end", "The reaction says it all", "This is why I play"],
        "motion": ["Pure chaos for {d} seconds", "Watch this go sideways", "Do not blink"],
        "laughter": ["I could not stop laughing", "The reaction at {p}"],
        "cuts": ["Every second gets worse", "Chaos, back to back"],
        "speech": ["He really said that", "Listen to this"],
    },
    "podcast": {
        "laughter": ["The whole room lost it", "Nobody was ready for this answer"],
        "speech": ["This take is going to start arguments", "The part everyone needs to hear"],
        "excitement": ["This is where it got heated", "He did not hold back"],
        "impact": ["The moment the mood changed"], "motion": ["Watch his face here"],
        "cuts": ["The fastest minute of the episode"],
    },
    "vlog": {
        "impact": ["I did not plan for this"], "excitement": ["This was the best part of the day"],
        "laughter": ["We could not stop laughing"], "motion": ["Things got real here"],
        "cuts": ["The whole day in one clip"], "speech": ["Nobody tells you this"],
    },
}


def hook_title(words: list[Word], start: float, end: float, top_signal: str, style: str, idx: int) -> tuple[str, str]:
    """Return (title, hook_line). Prefer a punchy spoken line; fall back to a style template."""
    text = text_in(words, start, min(end, start + 12))
    hook_line = " ".join(text.split()[:10])
    sentences = re.split(r"(?<=[.!?])\s+", text_in(words, start, end))
    best, best_score = "", 0.0
    for s in sentences:
        n = len(s.split())
        if not 3 <= n <= 10:
            continue
        score = 1.0 + (2 if HOOK_WORDS.search(s) else 0) + (1 if s.endswith(("!", "?")) else 0) - abs(n - 6) * 0.1
        if score > best_score:
            best, best_score = s, score
    if best and best_score >= 3:
        return best.strip(" .").capitalize(), hook_line
    bank = TEMPLATES.get(style, TEMPLATES["gaming"]).get(top_signal) or ["Wait for it"]
    title = bank[idx % len(bank)].format(d=int(end - start), p=fmt_ts(start))
    return title, hook_line


def pick_offline(sig: Signals, words: list[Word], n_clips: int, min_len: float, max_len: float,
                 style: str = "gaming") -> tuple[list[Moment], np.ndarray]:
    curve, parts = interest_curve(sig, words, style)
    n = len(curve)
    dur = sig.duration
    if dur <= min_len:
        why, stats = _reasons(sig, parts, 0, n, int(np.argmax(curve)) if n else 0, words, style)
        title, hook = hook_title(words, 0, dur, "motion", style, 0)
        return [Moment(0.0, dur, 50.0, title, why, hook_line=hook, signals=stats)], curve

    starts, ends = boundaries(sig, words)
    hop = sig.hop
    lengths = sorted({round(x) for x in np.linspace(min_len, max_len, 4)})
    cands: list[tuple[float, float, float, int]] = []
    for p in _peaks(curve, int(max(3.0, min_len / 3) / hop)):
        pt = p * hop
        for L in lengths:
            L = min(L, dur)
            s = float(np.clip(pt - 0.35 * L, 0, dur - L))
            s = _snap(s, starts, 2.0, "before")
            s = float(np.clip(s, 0, max(0.0, dur - min_len)))
            e = _snap(s + L, ends, 2.5, "after")
            e = float(np.clip(e, s + min_len, min(dur, s + max_len)))
            a, b = int(s / hop), max(int(s / hop) + 1, int(e / hop))
            win = curve[a:b]
            if len(win) == 0:
                continue
            top = np.sort(win)[::-1][: max(1, len(win) // 3)].mean()
            hook = curve[a: a + int(3 / hop)].mean() if b - a > 3 / hop else win.mean()
            dead = float((win < np.percentile(curve, 40)).mean())     # share of boring time
            score = 0.45 * top + 0.25 * curve[p] + 0.15 * hook + 0.15 * win.mean() - 0.12 * dead
            score *= 1.0 + 0.04 * (L - min_len) / max(1.0, max_len - min_len)  # tiny nudge to longer
            cands.append((score, s, e, p))
    cands.sort(reverse=True)

    picked: list[tuple[float, float, float, int]] = []
    for c in cands:
        _, s, e, _ = c
        if all(e <= ps or s >= pe for _, ps, pe, _ in picked):
            picked.append(c)
        if len(picked) >= n_clips:
            break

    if not picked:
        return [], curve
    hi = max(c[0] for c in cands) or 1.0
    moments: list[Moment] = []
    for i, (score, s, e, p) in enumerate(picked):
        a, b = int(s / hop), int(e / hop)
        why, stats = _reasons(sig, parts, a, b, p, words, style)
        top_sig = max(((k, v) for k, v in stats.items() if k in parts), key=lambda kv: kv[1])[0]
        title, hook = hook_title(words, s, e, top_sig, style, i)
        focus = [FocusPoint(round(float(t), 2), float(sig.focus_x[sig.index(t)]), float(sig.focus_y[sig.index(t)]))
                 for t in np.arange(s, e, hop)]
        moments.append(Moment(s, e, round(float(np.clip(100 * score / hi * 0.92, 0, 100)), 1), title, why,
                              hook_line=hook, focus=focus, signals=stats))
    moments.sort(key=lambda m: m.score, reverse=True)
    return moments, curve
