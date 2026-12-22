import json
import subprocess

import numpy as np
import pytest

from autoclip_astra.analysis import analyze
from autoclip_astra.captions import build_ass, group_words, words_from_lines
from autoclip_astra.media import probe
from autoclip_astra.moments import pick_offline
from autoclip_astra.pipeline import Options, parse_length, run, slug
from autoclip_astra.render import crop_box, output_size, plan_crop, render_clip
from autoclip_astra.transcribe import Word

from .conftest import requires_ffmpeg

pytestmark = requires_ffmpeg


@pytest.fixture(scope="module")
def signals(synthetic_video):
    return analyze(probe(synthetic_video))


def test_probe(synthetic_video):
    info = probe(synthetic_video)
    assert (info.width, info.height) == (640, 360)
    assert 39.5 < info.duration < 40.5
    assert info.has_audio and not info.is_vertical


def test_signals_find_the_loud_part(signals):
    t = signals.times
    loud = (t >= 22) & (t < 25)
    assert signals.excitement[loud].mean() > 5 * signals.excitement[~loud].mean()
    assert signals.loud_db[loud].mean() - signals.loud_db[~loud].mean() > 20


def test_signals_find_the_motion(signals):
    t = signals.times
    action = (t >= 20.5) & (t < 29.5)
    calm = (t > 2) & (t < 18)
    assert signals.motion[action].mean() > signals.motion[calm].mean() + 0.3
    # the moving box is on the right half of the frame
    assert np.median(signals.focus_x[action]) > 0.6


def test_pick_offline_picks_the_action(signals):
    moments, curve = pick_offline(signals, [], n_clips=2, min_len=8, max_len=12, style="gaming")
    assert len(moments) == 2
    best = moments[0]
    assert best.start < 24 and best.end > 23, "top clip must contain the explosion"
    for m in moments:
        assert 8 - 0.01 <= m.duration <= 12 + 0.01
        assert m.why and m.title
        assert 0 <= m.score <= 100
    a, b = sorted(moments, key=lambda m: m.start)
    assert a.end <= b.start, "clips must not overlap"
    assert len(curve) == len(signals.loud_db)


def test_crop_follows_action(synthetic_video, signals):
    info = probe(synthetic_video)
    moments, _ = pick_offline(signals, [], 1, 8, 12)
    plan = plan_crop(info, moments[0], zoom=1.0)
    assert (plan.cw, plan.ch) == (202, 360)
    centers = plan.xs + plan.cw / 2
    assert np.median(centers) > 640 * 0.6, "crop window should sit on the moving box (right side)"


def test_crop_and_output_sizes():
    assert crop_box(3840, 2160, 1.0) == (1214, 2160)
    assert crop_box(1080, 1920, 1.0) == (1080, 1920)
    assert crop_box(1080, 1920, 1.5) == (720, 1280)
    assert output_size(3840) == (2160, 3840)
    assert output_size(2160) == (1216, 2160)
    assert output_size(2400) == (1440, 2560)
    assert output_size(1080) == (1080, 1920)


def test_render_clip_is_vertical_and_plays(synthetic_video, signals, tmp_path):
    info = probe(synthetic_video)
    m = pick_offline(signals, [], 1, 3, 3)[0][0]
    words = [Word(m.start + 0.2, m.start + 0.7, "No"), Word(m.start + 0.7, m.start + 1.2, "way!")]
    out = tmp_path / "clip.mp4"
    r = render_clip(info, m, out, words, encoder="x264", quality=23)
    assert r["captions"] is True
    p = probe(out)
    assert (p.width, p.height) == (1080, 1920)
    assert abs(p.duration - m.duration) < 0.2
    # decode the whole file: fails if the stream is broken
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "null", "-"], check=True)


def test_captions_ass_word_highlight():
    words = [Word(10.0, 10.4, "this"), Word(10.4, 10.8, "is"), Word(10.8, 11.5, "insane!"), Word(12.5, 13.0, "next")]
    ass = build_ass(words, 10.0, 14.0, 1080, 1920, "gaming", hook_title="Wait for it")
    lines = [ln for ln in ass.splitlines() if ln.startswith("Dialogue:")]
    assert len(lines) == 5  # 4 words + hook card
    assert "PlayResY: 1920" in ass
    assert "0:00:00.00" in lines[1] and "INSANE!" in ass  # gaming style is upper case, clip-relative times
    assert "\\c&H0000D7FF" in ass
    assert [len(g) for g in group_words(words, 3)] == [3, 1]


def test_words_from_phrase_lines():
    w = words_from_lines([{"start": 5.0, "end": 7.0, "text": "hello there world"}])
    assert [x.text for x in w] == ["hello", "there", "world"]
    assert w[0].start == 5.0 and abs(w[-1].end - 7.0) < 1e-6


def test_parse_length_and_slug():
    assert parse_length("30-60") == (30.0, 60.0)
    assert parse_length("45") == (45.0, 45.0)
    with pytest.raises(ValueError):
        parse_length("60-30")
    assert slug("He did NOT see that coming!") == "he-did-not-see-that-coming"


def test_full_offline_pipeline(synthetic_video, tmp_path):
    opts = Options(clips=2, min_len=6, max_len=10, mode="offline", out_dir=tmp_path, whisper=False,
                   encoder="x264", quality=26)
    rep = run(synthetic_video, opts)
    assert rep["mode"] == "offline" and len(rep["clips"]) == 2
    out = tmp_path / "synthetic"
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert data["clips"][0]["render"]["height"] == 1920
    assert (out / "report.md").read_text(encoding="utf-8").startswith("# AutoClip Astra report")
    assert (out / "timeline.svg").exists()
    for c in data["clips"]:
        assert (out / c["file"]).stat().st_size > 10_000
        assert (out / c["thumbnail"]).exists()
