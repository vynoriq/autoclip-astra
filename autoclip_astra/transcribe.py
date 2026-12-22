"""Optional local transcript with word timings (faster-whisper). Used for captions and offline hooks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Word:
    start: float
    end: float
    text: str


def whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


def _cache_key(path: Path, model: str, lang: str | None) -> str:
    st = path.stat()
    raw = f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{model}|{lang}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def transcribe(path: str | Path, cache_dir: Path, model: str = "small", language: str | None = None,
               progress=None) -> list[Word]:
    """Return word-level transcript. Cached per file+model. Empty list if whisper missing."""
    path = Path(path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"transcript_{_cache_key(path, model, language)}.json"
    if cache.exists():
        return [Word(**w) for w in json.loads(cache.read_text(encoding="utf-8"))]
    if not whisper_available():
        return []
    from faster_whisper import WhisperModel

    from .media import decode_audio

    # decode with our ffmpeg (avoids PyAV version issues), 16 kHz mono float32 as whisper expects
    audio = decode_audio(path, 16000)
    wm = None
    ok = False
    for device, ctype in (("cuda", "float16"), ("cpu", "int8")):
        try:
            wm = WhisperModel(model, device=device, compute_type=ctype)
            segments, info = wm.transcribe(audio, language=language, word_timestamps=True,
                                           vad_filter=True, beam_size=5)
            words: list[Word] = []
            total = max(getattr(info, "duration", 0) or 1, 1)
            for seg in segments:
                for w in seg.words or []:
                    txt = w.word.strip()
                    if txt:
                        words.append(Word(float(w.start), float(w.end), txt))
                if progress:
                    progress(f"Transcribing ({device})", min(0.99, seg.end / total))
            ok = True
            break
        except Exception:
            words = []
            wm = None
            continue
    if ok:
        cache.write_text(json.dumps([asdict(w) for w in words]), encoding="utf-8")
    return words


def words_in(words: list[Word], start: float, end: float) -> list[Word]:
    return [w for w in words if w.end > start and w.start < end]


def text_in(words: list[Word], start: float, end: float) -> str:
    return " ".join(w.text for w in words_in(words, start, end)).strip()
