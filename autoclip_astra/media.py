"""ffmpeg / ffprobe helpers: probing, decoding signals, encoder detection."""

from __future__ import annotations

import functools
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class MediaError(RuntimeError):
    pass


def _bin(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise MediaError(f"{name} not found on PATH. Install ffmpeg (https://ffmpeg.org/download.html).")
    return path


def run(cmd: list[str], cwd: str | Path | None = None, capture: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=capture, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace")[-2000:] if capture else ""
        raise MediaError(f"command failed ({proc.returncode}): {' '.join(cmd[:6])} ...\n{err}")
    return proc


@dataclass
class VideoInfo:
    path: Path
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    rotation: int = 0

    @property
    def display_size(self) -> tuple[int, int]:
        if self.rotation in (90, 270, -90, -270):
            return self.height, self.width
        return self.width, self.height

    @property
    def is_vertical(self) -> bool:
        w, h = self.display_size
        return h / max(w, 1) >= 1.6

    def to_dict(self) -> dict:
        w, h = self.display_size
        return {
            "path": str(self.path),
            "duration": round(self.duration, 3),
            "width": w,
            "height": h,
            "fps": round(self.fps, 3),
            "has_audio": self.has_audio,
        }


def probe(path: str | Path) -> VideoInfo:
    path = Path(path)
    if not path.exists():
        raise MediaError(f"file not found: {path}")
    out = run([
        _bin("ffprobe"), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]).stdout
    data = json.loads(out)
    vstreams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"
                and not s.get("disposition", {}).get("attached_pic")]
    if not vstreams:
        raise MediaError("no video stream found")
    v = vstreams[0]
    num, _, den = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "30/1").partition("/")
    try:
        fps = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        fps = 30.0
    if not fps or fps != fps:
        fps = 30.0
    rotation = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rotation = int(round(float(sd["rotation"])))
    if "rotate" in (v.get("tags") or {}):
        rotation = int(v["tags"]["rotate"])
    duration = float(data.get("format", {}).get("duration") or v.get("duration") or 0)
    has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    return VideoInfo(path, duration, int(v["width"]), int(v["height"]), fps, has_audio, rotation)


def decode_audio(path: str | Path, sr: int = 16000, start: float | None = None,
                 duration: float | None = None) -> np.ndarray:
    """Decode mono float32 PCM at `sr` Hz."""
    cmd = [_bin("ffmpeg"), "-v", "error", "-nostdin"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    raw = run(cmd).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def decode_gray_frames(path: str | Path, fps: float = 4.0, width: int = 160) -> tuple[np.ndarray, int, int]:
    """Decode small grayscale frames at a fixed rate. Returns (frames[N,H,W] uint8, W, H)."""
    info = probe(path)
    dw, dh = info.display_size
    height = max(2, int(round(width * dh / dw / 2)) * 2)
    cmd = [
        _bin("ffmpeg"), "-v", "error", "-nostdin", "-i", str(path), "-an",
        "-vf", f"fps={fps},scale={width}:{height}:flags=area,format=gray",
        "-f", "rawvideo", "-",
    ]
    raw = run(cmd).stdout
    frame_size = width * height
    n = len(raw) // frame_size
    frames = np.frombuffer(raw[: n * frame_size], dtype=np.uint8).reshape(n, height, width)
    return frames, width, height


@functools.lru_cache(maxsize=1)
def available_encoders() -> frozenset[str]:
    try:
        out = run([_bin("ffmpeg"), "-hide_banner", "-encoders"]).stdout.decode("utf-8", "replace")
    except MediaError:
        return frozenset()
    names = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("V"):
            names.add(parts[1])
    return frozenset(names)


@functools.lru_cache(maxsize=1)
def nvenc_works() -> bool:
    """NVENC can be listed but unusable (no GPU / driver). Try a tiny encode."""
    if "h264_nvenc" not in available_encoders():
        return False
    try:
        run([
            _bin("ffmpeg"), "-v", "error", "-nostdin", "-f", "lavfi", "-i",
            "color=c=black:s=256x256:d=0.2", "-c:v", "h264_nvenc", "-f", "null", "-",
        ])
        return True
    except MediaError:
        return False


def video_encoder_args(prefer: str = "auto", quality: int = 17) -> list[str]:
    """High-quality H.264 settings. CRF/CQ ~16-18 keeps clips visually lossless for social upload."""
    use_nvenc = prefer == "nvenc" or (prefer == "auto" and nvenc_works())
    if use_nvenc:
        return [
            "-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq", "-rc", "vbr",
            "-cq", str(quality + 1), "-b:v", "0", "-spatial-aq", "1", "-temporal-aq", "1",
            "-profile:v", "high", "-pix_fmt", "yuv420p",
        ]
    return [
        "-c:v", "libx264", "-preset", "slow", "-crf", str(quality),
        "-profile:v", "high", "-pix_fmt", "yuv420p",
    ]


def encoder_name(prefer: str = "auto") -> str:
    return "h264_nvenc" if (prefer == "nvenc" or (prefer == "auto" and nvenc_works())) else "libx264"


def extract_frame(path: str | Path, t: float, out: str | Path, width: int | None = None) -> Path:
    vf = ["-vf", f"scale={width}:-2"] if width else []
    run([_bin("ffmpeg"), "-v", "error", "-nostdin", "-y", "-ss", f"{t:.3f}", "-i", str(path),
         "-frames:v", "1", *vf, "-q:v", "3", str(out)])
    return Path(out)


def ffmpeg_bin() -> str:
    return _bin("ffmpeg")


def has_libass() -> bool:
    try:
        out = run([_bin("ffmpeg"), "-hide_banner", "-filters"]).stdout.decode("utf-8", "replace")
    except MediaError:
        return False
    return any(line.split()[1:2] == ["ass"] for line in out.splitlines() if line.strip())
