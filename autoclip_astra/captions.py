"""Word-timed burned-in captions as an ASS file (rendered by libass inside ffmpeg)."""

from __future__ import annotations

from dataclasses import dataclass

from .transcribe import Word


@dataclass
class CaptionStyle:
    font: str
    size_ratio: float        # font size as a share of output height
    upper: bool
    max_words: int
    text_color: str          # ASS &HBBGGRR
    highlight: str
    outline_ratio: float
    box: bool


STYLES = {
    "gaming": CaptionStyle("Arial Black", 0.052, True, 3, "&H00FFFFFF", "&H0000D7FF", 0.0060, False),
    "podcast": CaptionStyle("Arial", 0.040, False, 5, "&H00FFFFFF", "&H0066E0A8", 0.0035, True),
    "vlog": CaptionStyle("Arial", 0.045, False, 4, "&H00FFFFFF", "&H0000D7FF", 0.0045, False),
}


def _ts(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")


def words_from_lines(lines: list[dict]) -> list[Word]:
    """Spread phrase-level speech (e.g. from Astra) over words by character length."""
    out: list[Word] = []
    for ln in lines:
        toks = str(ln["text"]).split()
        if not toks:
            continue
        span = max(0.2, float(ln["end"]) - float(ln["start"]))
        total = sum(len(t) + 1 for t in toks)
        t = float(ln["start"])
        for tok in toks:
            d = span * (len(tok) + 1) / total
            out.append(Word(t, t + d, tok))
            t += d
    return out


def group_words(words: list[Word], max_words: int) -> list[list[Word]]:
    groups: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur and (len(cur) >= max_words or w.start - cur[-1].end > 0.6
                    or cur[-1].text.endswith((".", "!", "?", ","))):
            groups.append(cur)
            cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    return groups


def build_ass(words: list[Word], clip_start: float, clip_end: float, width: int, height: int,
              style: str = "gaming", hook_title: str = "", hook_seconds: float = 2.8) -> str:
    """Words carry SOURCE times; output events are relative to the clip.

    `hook_title` (optional) adds a title card at the top for the first seconds.
    """
    st = STYLES.get(style, STYLES["gaming"])
    size = int(round(height * st.size_ratio))
    outline = max(2, int(round(height * st.outline_ratio)))
    margin_v = int(height * 0.26)     # above platform UI (captions, buttons)
    margin_h = int(width * 0.08)
    border_style = 3 if st.box else 1
    back = "&H64000000" if st.box else "&H00000000"
    header = (
        "[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\nScaledBorderAndShadow: yes\n"
        f"PlayResX: {width}\nPlayResY: {height}\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Cap,{st.font},{size},{st.text_color},{st.highlight},&H00000000,{back},-1,0,0,0,100,100,0,0,"
        f"{border_style},{outline},0,2,{margin_h},{margin_h},{margin_v},1\n"
        f"Style: Hook,{st.font},{int(height * 0.040)},&H00FFFFFF,&H00FFFFFF,&H00000000,&HB4000000,-1,0,0,0,"
        f"100,100,0,0,3,{max(8, int(height * 0.012))},0,8,{margin_h},{margin_h},{int(height * 0.12)},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    inside = [w for w in words if w.end > clip_start and w.start < clip_end]
    events: list[str] = []
    for g in group_words(inside, st.max_words):
        g_end = min(clip_end, g[-1].end + 0.35)
        for i, w in enumerate(g):
            a = max(clip_start, w.start)
            b = g[i + 1].start if i + 1 < len(g) else g_end
            if b - a < 0.04:
                continue
            parts = []
            for j, x in enumerate(g):
                t = _esc(x.text.upper() if st.upper else x.text)
                if j == i:
                    parts.append(f"{{\\c{st.highlight}\\fscx106\\fscy106}}{t}{{\\c{st.text_color}\\fscx100\\fscy100}}")
                else:
                    parts.append(t)
            events.append(f"Dialogue: 0,{_ts(a - clip_start)},{_ts(b - clip_start)},Cap,,0,0,0,,{' '.join(parts)}")
    if hook_title.strip():
        events.insert(0, f"Dialogue: 1,{_ts(0)},{_ts(hook_seconds)},Hook,,0,0,0,,{_esc(hook_title.strip())}")
    return header + "\n".join(events) + ("\n" if events else "")
