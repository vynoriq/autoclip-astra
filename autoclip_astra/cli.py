"""Command line: `autoclip input.mp4 ...` and `autoclip ui`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__, config
from .media import MediaError
from .pipeline import NeedsConfirmation, Options, parse_length, run


def _bar(msg: str, frac: float) -> None:
    width = 24
    fill = int(width * max(0.0, min(1.0, frac)))
    sys.stderr.write(f"\r[{'#' * fill}{'.' * (width - fill)}] {int(frac * 100):3d}%  {msg[:70]:<70}")
    sys.stderr.flush()
    if frac >= 1.0:
        sys.stderr.write("\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="autoclip",
        description="Find the best moments in a long video and cut ready-to-post 9:16 clips. "
                    "Uses GPT-6.3 Astra when OPENAI_API_KEY is set, local signals otherwise.",
        epilog="Web UI: autoclip ui [--port 8790]",
    )
    p.add_argument("input", help="video file (mp4, mov, mkv, webm ...)")
    p.add_argument("--clips", type=int, default=5, help="how many clips (default 5)")
    p.add_argument("--length", default="30-60", help="clip length range in seconds, e.g. 30-60 or 45")
    p.add_argument("--style", choices=["gaming", "podcast", "vlog"], default="gaming")
    p.add_argument("--mode", choices=["auto", "astra", "offline"], default="auto",
                   help="auto = Astra if a key is available, else offline")
    p.add_argument("--out", default="autoclip_output", help="output folder")
    p.add_argument("--yes", "-y", action="store_true", help="accept the Astra cost estimate and run")
    p.add_argument("--estimate", action="store_true", help="print the Astra cost estimate and exit")
    p.add_argument("--max-cost", type=float, default=None, help="refuse to call Astra above this many USD")
    p.add_argument("--strategy", choices=["auto", "full", "focus"], default="auto",
                   help="full = Astra watches everything; focus = only local pre-picks (cheap for long videos)")
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="medium",
                   help="Astra reasoning effort")
    p.add_argument("--no-captions", action="store_true", help="do not burn captions")
    p.add_argument("--hook-overlay", action="store_true", help="burn the hook title at the top for 2.8 s")
    p.add_argument("--no-whisper", action="store_true", help="skip the local transcript")
    p.add_argument("--whisper-model", default="small", help="faster-whisper model (tiny/base/small/medium/large-v3)")
    p.add_argument("--lang", default=None, help="spoken language code, e.g. en (auto-detect if empty)")
    p.add_argument("--zoom", type=float, default=1.0, help="punch-in on the action (1.0 = widest 9:16 crop)")
    p.add_argument("--encoder", choices=["auto", "nvenc", "x264"], default="auto")
    p.add_argument("--quality", type=int, default=17, help="CRF/CQ, lower = better (16-18 recommended)")
    p.add_argument("--version", action="version", version=f"autoclip-astra {__version__}")
    return p


def ui_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="autoclip ui", description="Local web UI (stays on this computer).")
    p.add_argument("--port", type=int, default=8790)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--out", default="autoclip_output")
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args(argv)
    from .server import serve
    serve(a.host, a.port, Path(a.out), open_browser=not a.no_browser)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "ui":
        return ui_main(argv[1:])
    a = build_parser().parse_args(argv)
    try:
        lo, hi = parse_length(a.length)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    opts = Options(
        clips=max(1, a.clips), min_len=lo, max_len=hi, style=a.style, mode=a.mode, out_dir=Path(a.out),
        captions=not a.no_captions, hook_overlay=a.hook_overlay, whisper=not a.no_whisper,
        whisper_model=a.whisper_model, language=a.lang, zoom=max(1.0, a.zoom), encoder=a.encoder,
        quality=a.quality, strategy=a.strategy, effort=a.effort, yes=a.yes, max_cost=a.max_cost,
        estimate_only=a.estimate,
    )
    if a.mode != "offline" and not config.api_key():
        if a.mode == "astra":
            print("error: Astra mode needs OPENAI_API_KEY (or a key saved in `autoclip ui`).", file=sys.stderr)
            return 2
        print("No OpenAI key found: running in OFFLINE mode (local audio + motion + transcript signals).\n"
              "Set OPENAI_API_KEY to let GPT-6.3 Astra watch and listen to the video.", file=sys.stderr)
    try:
        report = run(a.input, opts, progress=_bar)
    except NeedsConfirmation as nc:
        sys.stderr.write("\n")
        print(nc.estimate.summary(), file=sys.stderr)
        print("Nothing was sent. Re-run with --yes to accept, or --mode offline for a free run.", file=sys.stderr)
        return 3
    except (MediaError, RuntimeError, FileNotFoundError) as exc:
        sys.stderr.write("\n")
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if "estimate" in report and "clips" not in report:
        e = report["estimate"]
        print(f"\nAstra estimate ({e['strategy']}): {e['requests']} request(s), ~{e['seconds_sent'] / 60:.1f} min "
              f"of video, {e['input_tokens_expected']:,} input tokens expected.\n"
              f"Cost: ${e['usd_expected']:.2f} expected (${e['usd_low']:.2f} to ${e['usd_high']:.2f})"
              + (" at the long-context rate" if e["long_context"] else ""))
        return 0
    print(f"\n{len(report['clips'])} clip(s) in {report['out_dir']}  [{report['mode']} mode]")
    for c in report["clips"]:
        print(f"  {c['rank']:02d}  {c['start_ts']:>9} - {c['end_ts']:<9} {c['duration']:5.1f}s  "
              f"score {c['score']:5.1f}  {c['title']}")
    print(f"Report: {Path(report['out_dir']) / 'report.md'}")
    return 0
