"""Tests for the "sss." lead-in marker used to trim leading TTS artifacts.

The marker lets the trimmer remove the Qwen leading burst without guessing
from speech shape (the old heuristic could cut a first syllable).
"""

import numpy as np
import pytest

from backend.utils import chunked_tts
from backend.utils.audio import (
    LEAD_IN_MARKER,
    build_trim_fn,
    engine_uses_lead_marker,
    trim_leading_artifact,
    trim_leading_marker,
    trim_tts_output,
)

SR = 24000


def _tone(duration_s: float, freq: float = 180.0) -> np.ndarray:
    t = np.arange(int(SR * duration_s)) / SR
    return (
        0.2 * np.sin(2 * np.pi * freq * t) + 0.05 * np.sin(2 * np.pi * 2 * freq * t)
    ).astype(np.float32)


def _sibilant(duration_s: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    n = int(SR * duration_s)
    noise = rng.standard_normal(n).astype(np.float32)
    spectrum = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    spectrum[freqs < 3000.0] = 0.0
    out = np.fft.irfft(spectrum, n).astype(np.float32)
    out *= 0.2 / (np.max(np.abs(out)) + 1e-9)
    return out


def _silence(duration_s: float) -> np.ndarray:
    return np.zeros(int(SR * duration_s), dtype=np.float32)


def _marked_audio(speech_s: float = 0.5) -> np.ndarray:
    """Artifact burst + sibilant marker + pause + speech."""
    return np.concatenate(
        [
            _tone(0.08, 80.0),
            _silence(0.02),
            _sibilant(0.12),
            _silence(0.20),
            _tone(speech_s),
        ]
    )


class _FakeBackend:
    def __init__(self):
        self.texts: list[str] = []

    async def generate(self, text, voice_prompt, language="en", seed=None, instruct=None):
        self.texts.append(text)
        if text.startswith(LEAD_IN_MARKER):
            return _marked_audio(), SR
        return _tone(0.5), SR


def test_trim_leading_marker_cuts_artifact_and_marker_but_keeps_preroll():
    audio = _marked_audio()
    trimmed = trim_leading_marker(audio, SR)
    # 80ms artifact + 20ms gap + 120ms sibilant + 200ms pause = 420ms,
    # minus 30ms preroll before speech = 390ms trimmed.
    assert len(audio) - len(trimmed) == pytest.approx(int(SR * 0.390), abs=2 * (SR // 100))
    # The kept tail matches the original speech (plus preroll silence).
    assert np.array_equal(trimmed[-int(SR * 0.3) :], audio[-int(SR * 0.3) :])


def test_trim_leading_marker_leaves_unmarked_audio_alone():
    # Speech that starts with a sibilant and no marker must never be trimmed.
    speech = np.concatenate([_sibilant(0.10), _tone(0.5)])
    assert np.array_equal(trim_leading_marker(speech, SR), speech)
    # Plain voiced speech too.
    plain = _tone(0.5)
    assert np.array_equal(trim_leading_marker(plain, SR), plain)


def test_trim_leading_marker_requires_a_pause_after_sibilant():
    # Sibilant followed immediately by speech has no marker pause -> untouched.
    audio = np.concatenate([_sibilant(0.10), _tone(0.5)])
    assert np.array_equal(trim_leading_marker(audio, SR), audio)


def test_old_shape_heuristic_is_no_longer_in_the_trim_pipeline():
    # The shape heuristic used to be applied to every engine and could cut a
    # first syllable; build_trim_fn now only returns the trailing trimmer.
    assert build_trim_fn("qwen") is None
    assert build_trim_fn("kokoro") is None
    assert build_trim_fn("chatterbox") is trim_tts_output
    # Kept exported for scripts/clean_leading_artifacts.py.
    assert callable(trim_leading_artifact)


def test_marker_engines():
    assert engine_uses_lead_marker("qwen")
    assert engine_uses_lead_marker("qwen_custom_voice")
    assert engine_uses_lead_marker("qwen_voice_design")
    assert not engine_uses_lead_marker("kokoro")
    assert not engine_uses_lead_marker("chatterbox")


@pytest.mark.asyncio
async def test_generate_chunked_prefixes_marker_and_trims_it():
    backend = _FakeBackend()
    audio, sample_rate = await chunked_tts.generate_chunked(
        backend,
        "¡Hola Mundo!",
        {"voice_type": "cloned"},
        lead_marker=True,
    )
    assert backend.texts == [f"{LEAD_IN_MARKER}¡Hola Mundo!"]
    assert sample_rate == SR
    # 0.5s speech plus the 30ms preroll kept before the speech onset.
    assert len(audio) == pytest.approx(int(SR * 0.53), abs=2 * (SR // 100))


@pytest.mark.asyncio
async def test_generate_chunked_without_marker_keeps_text_verbatim():
    backend = _FakeBackend()
    await chunked_tts.generate_chunked(backend, "¡Hola Mundo!", {})
    assert backend.texts == ["¡Hola Mundo!"]


@pytest.mark.asyncio
async def test_generate_chunked_for_engine_enables_marker_only_for_qwen():
    qwen_backend = _FakeBackend()
    await chunked_tts.generate_chunked_for_engine(
        qwen_backend,
        "Hola",
        {},
        engine="qwen",
    )
    assert qwen_backend.texts == [f"{LEAD_IN_MARKER}Hola"]

    kokoro_backend = _FakeBackend()
    await chunked_tts.generate_chunked_for_engine(
        kokoro_backend,
        "Hola",
        {},
        engine="kokoro",
    )
    assert kokoro_backend.texts == ["Hola"]


@pytest.mark.asyncio
async def test_generate_chunked_marks_each_paragraph():
    backend = _FakeBackend()
    audio, _ = await chunked_tts.generate_chunked(
        backend,
        "Primera.\nSegunda.",
        {},
        paragraph_pause_ms=500,
        lead_marker=True,
    )
    assert backend.texts == [
        f"{LEAD_IN_MARKER}Primera.",
        f"{LEAD_IN_MARKER}Segunda.",
    ]
    # (0.5s speech + 30ms preroll) x 2 + 0.5s paragraph pause.
    assert len(audio) == pytest.approx(int(SR * 1.56), abs=3 * (SR // 100))
