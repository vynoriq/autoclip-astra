import shutil
import subprocess
from pathlib import Path

import pytest

from autoclip_astra import config

FFMPEG = shutil.which("ffmpeg")
requires_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Never touch the real settings or a real key during tests."""
    home = tmp_path / "home"
    monkeypatch.setattr(config, "HOME", home)
    monkeypatch.setattr(config, "SETTINGS", home / "settings.json")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return home


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory) -> Path:
    """40 s, 640x360 landscape. A box sits still on the left, then 20-30 s a box races around on the
    RIGHT side; 22-25 s the audio explodes (loud noise). Everything else is a quiet hum."""
    if FFMPEG is None:
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("media") / "synthetic.mp4"
    bg = "color=c=0x303030:s=640x360:r=30:d=40"
    box = "color=c=white:s=70x70:r=30:d=40"
    graph = ("[0]drawbox=x=60:y=150:w=60:h=60:color=0x909090:t=fill[bg];"
             "[bg][1]overlay=x='480+60*sin(t*9)':y='150+120*sin(t*7)':enable='between(t,20,30)',"
             "format=yuv420p[v]")
    audio = "aevalsrc='if(between(t,22,25),0.8*(random(0)*2-1),0.01*sin(2*PI*220*t))':s=48000:d=40"
    subprocess.run([
        FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", bg, "-f", "lavfi", "-i", box, "-f", "lavfi", "-i", audio,
        "-filter_complex", graph, "-map", "[v]", "-map", "2:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", "-t", "40", str(out),
    ], check=True)
    return out
