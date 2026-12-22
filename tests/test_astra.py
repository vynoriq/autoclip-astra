import json
from types import SimpleNamespace

import pytest

from autoclip_astra import astra
from autoclip_astra.media import VideoInfo
from autoclip_astra.pipeline import NeedsConfirmation, Options, run

from .conftest import requires_ffmpeg


class FakeFiles:
    def __init__(self):
        self.created, self.deleted = [], []

    def create(self, file, purpose):
        assert purpose == "user_data"
        assert file.read(4)  # a real proxy file was produced
        fid = f"file-test{len(self.created) + 1}"
        self.created.append(fid)
        return SimpleNamespace(id=fid)

    def delete(self, fid):
        self.deleted.append(fid)


class FakeResponses:
    """Mimics client.responses.create for gpt-6.3-astra with server-side video_read."""

    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(id="resp_test", output_text=json.dumps(self.payload),
                               usage=SimpleNamespace(input_tokens=41_000, output_tokens=3_000))


class FakeClient:
    def __init__(self, payload):
        self.files = FakeFiles()
        self.responses = FakeResponses(payload)


MOCK = {
    "moments": [
        {
            "segment_id": "S1", "start_seconds": 20.5, "end_seconds": 29.0, "score": 94,
            "title": "The box goes completely wild", "hook_line": "Wait, what is it doing?",
            "why": ["At 22 s a burst of noise hits right as the box starts darting around.",
                    "Fast movement on the right side for the whole clip."],
            "focus": [{"t": 21, "x": 0.8, "y": 0.5}, {"t": 25, "x": 0.82, "y": 0.45}, {"t": 28, "x": 0.78, "y": 0.5}],
            "speech": [{"start": 21.0, "end": 23.0, "text": "wait what is it doing"}],
        },
        {
            "segment_id": "S1", "start_seconds": 2.0, "end_seconds": 9.0, "score": 31,
            "title": "Calm before the storm", "hook_line": "", "why": ["Quiet setup."],
            "focus": [], "speech": [],
        },
        {   # overlaps the first one: must be dropped
            "segment_id": "S1", "start_seconds": 24.0, "end_seconds": 31.0, "score": 50,
            "title": "dup", "hook_line": "", "why": [], "focus": [], "speech": [],
        },
    ]
}


def test_request_shape_matches_docs():
    info = VideoInfo(path=None, duration=600, width=1920, height=1080, fps=30, has_audio=True)  # type: ignore[arg-type]
    strategy, segs = astra.plan_segments(info, "full", 8.0)
    assert strategy == "full" and len(segs) == 2
    assert segs[1].start < segs[0].end  # small overlap so a moment on the seam is not lost
    schema = astra.MOMENT_SCHEMA["properties"]["moments"]["items"]
    assert set(schema["required"]) == set(schema["properties"])  # strict structured outputs rule


def test_cost_estimate_tiers():
    seg = [astra.Segment("S1", 0, 300)]
    e = astra.estimate_cost(seg, scan_fps=1.0, effort="medium")
    assert e.usd_low < e.usd_expected < e.usd_high
    assert not e.long_context and e.requests == 1
    # one 10 min window at ~1 fps is ~318K tokens: over 272K, so the long-context rate must be flagged
    e2 = astra.estimate_cost([astra.Segment("S1", 0, 600)], strategy="focus")
    assert e2.long_context and e2.requests == 1
    # many short focus windows are packed into a few requests, each under budget
    wins = [astra.Segment(f"S{i}", i * 300, i * 300 + 90) for i in range(12)]
    e4 = astra.estimate_cost(wins, strategy="focus")
    assert 2 <= e4.requests <= 4 and not e4.long_context
    mins = astra.chunk_minutes_for_standard_rate(1.0)
    e3 = astra.estimate_cost([astra.Segment("S1", 0, mins * 60)])
    assert not e3.long_context, "default chunk size must stay on the standard rate"


def test_parse_moments_offsets_and_overlap():
    segs = [astra.Segment("S1", 100.0, 400.0)]
    ms = astra.parse_moments(MOCK, segs, duration=500, min_len=5, max_len=12)
    assert [m.title for m in ms] == ["The box goes completely wild", "Calm before the storm"]
    assert ms[0].start == 120.5 and ms[0].source == "astra"
    assert ms[0].focus[0].t == 121 and ms[0].speech[0]["start"] == 121.0


@requires_ffmpeg
def test_astra_pipeline_with_mock(synthetic_video, tmp_path):
    client = FakeClient(MOCK)
    opts = Options(clips=2, min_len=6, max_len=10, mode="astra", out_dir=tmp_path, whisper=False,
                   encoder="x264", quality=26, client=client, yes=True)
    rep = run(synthetic_video, opts)

    call = client.responses.calls[0]
    assert call["model"] == "gpt-6.3-astra"
    assert call["tools"] == [{"type": "video_read", "execution": "server"}]
    content = call["input"][0]["content"]
    assert content[0] == {"type": "input_video_reference", "execution": "server", "file_id": "file-test1"}
    assert content[-1]["type"] == "input_text" and "9:16" in content[-1]["text"]
    assert call["text"]["format"]["type"] == "json_schema" and call["text"]["format"]["strict"] is True
    assert client.files.deleted == client.files.created, "uploads are cleaned up"

    assert rep["mode"] == "astra" and rep["model"] == "gpt-6.3-astra"
    assert [c["title"] for c in rep["clips"]] == ["The box goes completely wild", "Calm before the storm"]
    top = rep["clips"][0]
    assert top["render"]["captions"] is True, "Astra speech lines become captions when there is no transcript"
    assert top["render"]["crop_path"][0][1] > 300, "crop uses Astra's focus points (right side)"
    assert rep["usage"]["input_tokens"] == 41_000 and rep["usage"]["usd_actual"] > 0


@requires_ffmpeg
def test_astra_requires_confirmation_before_upload(synthetic_video, tmp_path):
    client = FakeClient(MOCK)
    opts = Options(clips=1, min_len=6, max_len=10, mode="astra", out_dir=tmp_path, whisper=False, client=client)
    with pytest.raises(NeedsConfirmation) as exc:
        run(synthetic_video, opts)
    assert exc.value.estimate.usd_expected > 0
    assert client.files.created == [] and client.responses.calls == []


@requires_ffmpeg
def test_max_cost_guard(synthetic_video, tmp_path):
    client = FakeClient(MOCK)
    opts = Options(clips=1, min_len=6, max_len=10, mode="astra", out_dir=tmp_path, whisper=False,
                   client=client, yes=True, max_cost=0.0001)
    with pytest.raises(RuntimeError, match="max-cost"):
        run(synthetic_video, opts)
    assert client.files.created == []


def test_astra_mode_without_key_errors(tmp_path):
    from autoclip_astra.pipeline import resolve_mode
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        resolve_mode(Options(mode="astra"))
    assert resolve_mode(Options(mode="auto"))[0] == "offline"
