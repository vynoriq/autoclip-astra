"""Human-readable report (Markdown) and a dependency-free SVG timeline."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape


def timeline_svg(curve: list[float], clips: list[dict], duration: float, width: int = 1200, height: int = 180) -> str:
    pad_l, pad_r, top, base = 16, 16, 18, height - 34
    w = width - pad_l - pad_r
    hmax = max(curve) if curve and max(curve) > 0 else 1.0

    def x(t: float) -> float:
        return pad_l + w * (t / max(duration, 1e-6))

    pts = [f"{x(i + 0.5):.1f},{base - (base - top) * (v / hmax):.1f}" for i, v in enumerate(curve)]
    area = f"{pad_l},{base} " + " ".join(pts) + f" {x(len(curve)):.1f},{base}" if pts else ""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'font-family="ui-monospace, Menlo, Consolas, monospace" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="#f4f1ea"/>',
    ]
    for c in clips:
        x0, x1 = x(c["start"]), x(c["end"])
        parts.append(f'<rect x="{x0:.1f}" y="{top - 6}" width="{max(2, x1 - x0):.1f}" height="{base - top + 6}" '
                     'fill="#e8471c" fill-opacity="0.13"/>')
        parts.append(f'<line x1="{x0:.1f}" x2="{x0:.1f}" y1="{top - 6}" y2="{base}" stroke="#e8471c" stroke-width="1.5"/>')
        parts.append(f'<text x="{x0 + 4:.1f}" y="{top + 6}" fill="#e8471c" font-weight="700">{c["rank"]:02d}</text>')
    if area:
        parts.append(f'<polygon points="{area}" fill="#1d1b17" fill-opacity="0.10"/>')
        parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="#1d1b17" stroke-width="1.6"/>')
    parts.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{base}" y2="{base}" stroke="#1d1b17"/>')
    ticks = 6
    for i in range(ticks + 1):
        t = duration * i / ticks
        m, s = divmod(int(t), 60)
        h, m = divmod(m, 60)
        label = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
        anchor = "start" if i == 0 else "end" if i == ticks else "middle"
        parts.append(f'<text x="{x(t):.1f}" y="{base + 18}" fill="#6b665c" text-anchor="{anchor}">{label}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def write_markdown(report: dict, path: Path) -> None:
    v = report["video"]
    lines = [
        f"# AutoClip Astra report: {escape(Path(v['path']).name)}",
        "",
        f"- Mode: **{report['mode']}**" + (f" (`{report['model']}`)" if report.get("model") else ""),
        f"- Source: {v['width']}x{v['height']}, {v['fps']:.0f} fps, {v['duration'] / 60:.1f} min",
        f"- Style: {report['style']} | clip length {report['length_range'][0]:.0f}-{report['length_range'][1]:.0f} s"
        f" | encoder {report['encoder']}",
        f"- Transcript words: {report['transcript_words']} | time taken: {report['seconds_taken']} s",
    ]
    if report.get("usage"):
        u = report["usage"]
        lines.append(f"- Astra usage: {u.get('input_tokens', 0):,} input / {u.get('output_tokens', 0):,} output "
                     f"tokens, about ${u.get('usd_actual', 0):.2f}")
    lines += ["", "![timeline](timeline.svg)", "", "| # | Clip | Time | Length | Score | Hook title |",
              "|---|------|------|--------|-------|------------|"]
    for c in report["clips"]:
        lines.append(f"| {c['rank']} | [{Path(c['file']).name}]({c['file']}) | {c['start_ts']} to {c['end_ts']} | "
                     f"{c['duration']:.1f} s | {c['score']:.0f} | {c['title']} |")
    for c in report["clips"]:
        lines += ["", f"## {c['rank']:02d}. {c['title']}", ""]
        if c.get("thumbnail"):
            lines.append(f"<img src=\"{c['thumbnail']}\" width=\"180\" align=\"right\">")
        lines.append(f"**{c['start_ts']} to {c['end_ts']}**, score {c['score']:.0f}/100, "
                     f"{c['render']['width']}x{c['render']['height']}")
        if c.get("hook_line"):
            lines.append(f"\nOpening line: \"{c['hook_line']}\"")
        lines.append("\nWhy this moment:")
        lines += [f"- {w}" for w in c["why"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
