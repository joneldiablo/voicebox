"""
Audio processing utilities.
"""

import logging
import math
import numpy as np
import soundfile as sf
import librosa
from typing import Callable, Tuple, Optional

logger = logging.getLogger("voicebox.audio")

# Prefix added to the text sent to engines that emit a leading burst/decay
# artifact (Qwen3-TTS family). "sss." makes the model start with a clean /s/
# sibilant followed by a sentence pause, so we can remove the artifact and
# the marker itself without guessing where speech begins.
LEAD_IN_MARKER = "sss. "
LEAD_MARKER_ENGINES = frozenset({"qwen", "qwen_custom_voice", "qwen_voice_design"})


def engine_uses_lead_marker(engine: str) -> bool:
    """Whether *engine* should get the sibilant lead-in marker for trimming."""
    return engine in LEAD_MARKER_ENGINES


def normalize_audio(
    audio: np.ndarray,
    target_db: float = -20.0,
    peak_limit: float = 0.85,
) -> np.ndarray:
    """
    Normalize audio to target loudness with peak limiting.
    
    Args:
        audio: Input audio array
        target_db: Target RMS level in dB
        peak_limit: Peak limit (0.0-1.0)
        
    Returns:
        Normalized audio array
    """
    # Convert to float32
    audio = audio.astype(np.float32)
    
    # Calculate current RMS
    rms = np.sqrt(np.mean(audio**2))
    
    # Calculate target RMS
    target_rms = 10**(target_db / 20)
    
    # Apply gain
    if rms > 0:
        gain = target_rms / rms
        audio = audio * gain
    
    # Peak limiting
    audio = np.clip(audio, -peak_limit, peak_limit)
    
    return audio


def load_audio(
    path: str,
    sample_rate: int = 24000,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Load audio file with normalization.
    
    Args:
        path: Path to audio file
        sample_rate: Target sample rate
        mono: Convert to mono
        
    Returns:
        Tuple of (audio_array, sample_rate)
    """
    audio, sr = librosa.load(path, sr=sample_rate, mono=mono)
    return audio, sr


def save_audio(
    audio: np.ndarray,
    path: str,
    sample_rate: int = 24000,
) -> None:
    """
    Save audio file with atomic write and error handling.

    Writes to a temporary file first, then atomically renames to the
    target path.  This prevents corrupted/partial WAV files if the
    process is interrupted mid-write.

    Args:
        audio: Audio array
        path: Output path
        sample_rate: Sample rate

    Raises:
        OSError: If file cannot be written
    """
    from pathlib import Path
    import os

    temp_path = f"{path}.tmp"
    try:
        # Ensure parent directory exists
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        # Write to temporary file first (explicit format since .tmp
        # extension is not recognised by soundfile)
        sf.write(temp_path, audio, sample_rate, format='WAV')

        # Atomic rename to final path
        os.replace(temp_path, path)

    except Exception as e:
        # Clean up temp file on failure
        try:
            if Path(temp_path).exists():
                Path(temp_path).unlink()
        except Exception:
            pass  # Best effort cleanup

        raise OSError(f"Failed to save audio to {path}: {e}") from e


def quiet_cut_bounds(audio: np.ndarray, sr: int, window: float, search: float) -> list[tuple[int, int]]:
    """Sample ranges of about ``window`` seconds, cut at the quietest 100 ms within ``search`` seconds of each boundary."""
    total = len(audio)
    step = int(window * sr)
    if total <= step + int(search * sr):
        return [(0, total)]
    frame = int(0.1 * sr)
    bounds: list[tuple[int, int]] = []
    start = 0
    while total - start > step + int(search * sr):
        target = start + step
        lo, hi = max(start + frame, target - int(search * sr)), min(total - frame, target + int(search * sr))
        region = audio[lo:hi]
        n = len(region) // frame
        if n > 0:
            energy = (region[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
            cut = lo + int(np.argmin(energy)) * frame + frame // 2
        else:
            cut = target
        bounds.append((start, cut))
        start = cut
    bounds.append((start, total))
    return bounds


def has_tts_runaway(
    audio: np.ndarray,
    sample_rate: int = 24000,
    frame_ms: int = 20,
    silence_threshold_db: float = -40.0,
    max_internal_silence_ms: int = 2000,
) -> bool:
    """Detect speech followed by a long silence and then more output.

    This shape is a reliable signal that a TTS model missed EOS and resumed
    with hallucinated speech or codec noise. Leading and trailing silence do
    not count because they are not bounded by non-silent audio.
    """
    frame_len = int(sample_rate * frame_ms / 1000)
    if frame_len == 0 or len(audio) < frame_len:
        return False

    n_frames = len(audio) // frame_len
    threshold_linear = 10 ** (silence_threshold_db / 20)
    max_silence_frames = int(max_internal_silence_ms / frame_ms)
    seen_speech = False
    consecutive_silence = 0

    for i in range(n_frames):
        frame = audio[i * frame_len : (i + 1) * frame_len]
        is_speech = np.sqrt(np.mean(frame**2)) >= threshold_linear
        if is_speech:
            if seen_speech and consecutive_silence >= max_silence_frames:
                return True
            seen_speech = True
            consecutive_silence = 0
        elif seen_speech:
            consecutive_silence += 1

    return False


def trim_tts_output(
    audio: np.ndarray,
    sample_rate: int = 24000,
    frame_ms: int = 20,
    silence_threshold_db: float = -40.0,
    min_silence_ms: int = 200,
    max_internal_silence_ms: int | None = 1000,
    fade_ms: int = 30,
    min_continuation_ms: int = 1500,
) -> np.ndarray:
    """
    Trim trailing silence and post-silence hallucination from TTS output.

    Chatterbox sometimes produces ``[speech][silence][hallucinated noise]``.
    This detects internal silence gaps longer than *max_internal_silence_ms*
    and cuts the audio there only when less than *min_continuation_ms* of
    speech remains. It then trims trailing silence and applies a short cosine
    fade-out.

    Args:
        audio: Input audio array (mono float32)
        sample_rate: Sample rate in Hz
        frame_ms: Frame size for RMS energy calculation
        silence_threshold_db: dB threshold below which a frame is silence
        min_silence_ms: Minimum trailing silence to keep
        max_internal_silence_ms: Minimum silence gap to consider for an
            internal cut. The gap is kept when at least
            ``min_continuation_ms`` of speech follows it. ``None`` disables
            the internal cut and only trims the edges.
        fade_ms: Cosine fade-out duration in ms
        min_continuation_ms: Minimum remaining speech duration required to
            keep a long internal silence gap.

    Returns:
        Trimmed audio array
    """
    frame_len = int(sample_rate * frame_ms / 1000)
    if frame_len == 0 or len(audio) < frame_len:
        return audio

    n_frames = len(audio) // frame_len
    threshold_linear = 10 ** (silence_threshold_db / 20)

    # Compute per-frame RMS
    rms = np.array(
        [
            np.sqrt(np.mean(audio[i * frame_len : (i + 1) * frame_len] ** 2))
            for i in range(n_frames)
        ]
    )
    is_speech = rms >= threshold_linear

    # Find first speech frame
    first_speech = 0
    for i, s in enumerate(is_speech):
        if s:
            first_speech = max(0, i - 1)  # keep 1 frame padding
            break

    # Walk forward from first speech; cut at long internal silence gaps
    cut_frame = n_frames
    if max_internal_silence_ms is not None:
        max_silence_frames = int(max_internal_silence_ms / frame_ms)
        speech_suffix_frames = np.cumsum(is_speech[::-1])[::-1]
        i = first_speech
        while i < n_frames:
            if is_speech[i]:
                i += 1
                continue

            silence_start = i
            while i < n_frames and not is_speech[i]:
                i += 1

            if i - silence_start < max_silence_frames:
                continue

            speech_after_frames = speech_suffix_frames[i] if i < n_frames else 0
            if speech_after_frames * frame_ms >= min_continuation_ms:
                continue

            cut_frame = silence_start
            break

    # Trim trailing silence from the cut point
    min_silence_frames = int(min_silence_ms / frame_ms)
    end_frame = cut_frame
    while end_frame > first_speech and not is_speech[end_frame - 1]:
        end_frame -= 1
    # Keep a short tail
    end_frame = min(end_frame + min_silence_frames, cut_frame)

    # Convert frames back to samples
    start_sample = first_speech * frame_len
    end_sample = min(end_frame * frame_len, len(audio))

    trimmed = audio[start_sample:end_sample].copy()

    # Cosine fade-out
    fade_samples = int(sample_rate * fade_ms / 1000)
    if fade_samples > 0 and len(trimmed) > fade_samples:
        fade = np.cos(np.linspace(0, np.pi / 2, fade_samples)) ** 2
        trimmed[-fade_samples:] *= fade

    return trimmed


def trim_leading_artifact(
    audio: np.ndarray,
    sample_rate: int = 24000,
    frame_ms: int = 10,
    burst_threshold_db: float = -38.0,
    dip_threshold_db: float = -58.0,
    min_dip_ms: int = 30,
    max_burst_ms: int = 800,
    lookahead_ms: int = 1200,
    speech_after_db: float = -45.0,
    decay_diff_db: float = 6.0,
    margin_ms: int = 20,
    fade_ms: int = 10,
) -> np.ndarray:
    """
    Remove the leading "beat" artifact some TTS engines emit at the start of
    each chunk (e.g. Qwen3-TTS: a short breath/noise burst that decays into
    silence before the real speech begins).

    Signature it looks for:  [loud burst] -> [monotonic decay] -> [deep
    silence dip] -> [real speech].  Only trims when ALL conditions hold, so
    audio that starts with real speech is left untouched.

    Args:
        audio: Input audio array (mono float32)
        sample_rate: Sample rate in Hz
        frame_ms: Frame size for RMS energy calculation
        burst_threshold_db: First frame above this dB counts as burst start
        dip_threshold_db: Frames below this dB count as the silence dip
        min_dip_ms: Minimum dip duration to qualify
        max_burst_ms: Dip must appear within this many ms of burst start
        lookahead_ms: After the dip, real speech must appear within this window
        speech_after_db: "Real speech" = frames above this dB in lookahead
        decay_diff_db: Mean RMS of burst's first half must be this many dB
                       louder than the second half (decay signature)
        margin_ms: Extra silence kept after the dip before the trim point
        fade_ms: Cosine fade-in applied at the new start

    Returns:
        Trimmed audio array (unchanged if no artifact is detected)
    """
    frame_len = int(sample_rate * frame_ms / 1000)
    if frame_len == 0 or len(audio) < frame_len * 4:
        return audio

    n_frames = len(audio) // frame_len
    rms = np.array(
        [
            np.sqrt(np.mean(audio[i * frame_len : (i + 1) * frame_len] ** 2))
            for i in range(n_frames)
        ]
    )
    db = 20.0 * np.log10(rms + 1e-12)

    burst_threshold = burst_threshold_db
    dip_threshold = dip_threshold_db
    min_dip_frames = max(1, int(min_dip_ms / frame_ms))
    max_burst_frames = int(max_burst_ms / frame_ms)
    lookahead_frames = int(lookahead_ms / frame_ms)

    # 1) Find first "loud" frame (burst start)
    loud_idx = np.where(db > burst_threshold)[0]
    if len(loud_idx) == 0:
        return audio
    burst_start = int(loud_idx[0])

    # 2) Find the first deep-silence dip after the burst (within max_burst_ms)
    dip_start = -1
    dip_len = 0
    i = burst_start + 1
    limit = min(n_frames, burst_start + max_burst_frames + min_dip_frames)
    while i < limit:
        if db[i] < dip_threshold:
            j = i
            while j < limit and db[j] < dip_threshold:
                j += 1
            if j - i >= min_dip_frames:
                dip_start = i
                dip_len = j - i
                break
            i = j
        else:
            i += 1

    if dip_start == -1:
        return audio

    # 3) Decay signature: first half of the burst must be clearly louder
    #    than the second half (the artifact decays; real speech does not).
    seg = db[burst_start:dip_start]
    if len(seg) >= 4:
        half = len(seg) // 2
        first_half = seg[:half]
        second_half = seg[half : half * 2]
        if float(np.mean(first_half) - np.mean(second_half)) < decay_diff_db:
            return audio

    # 4) Real speech must resume after the dip
    after_start = dip_start + dip_len
    window_end = min(n_frames, after_start + lookahead_frames)
    if window_end <= after_start:
        return audio
    if float(np.max(db[after_start:window_end])) < speech_after_db:
        return audio

    # 5) Trim to just past the dip (+ small margin into the silence)
    margin_frames = int(margin_ms / frame_ms)
    trim_frame = after_start + margin_frames
    start_sample = min(trim_frame * frame_len, len(audio) - 1)

    trimmed = audio[start_sample:].copy()

    # Short cosine fade-in to avoid any click at the new start
    fade_samples = int(sample_rate * fade_ms / 1000)
    if fade_samples > 0 and len(trimmed) > fade_samples:
        fade = np.sin(np.linspace(0, np.pi / 2, fade_samples)) ** 2
        trimmed[:fade_samples] *= fade

    return trimmed


def trim_leading_marker(
    audio: np.ndarray,
    sample_rate: int = 24000,
    frame_ms: int = 10,
    sibilant_hf_ratio: float = 0.2,
    sibilant_zcr: float = 0.12,
    sibilant_min_db: float = -50.0,
    min_sibilant_ms: int = 40,
    max_marker_start_ms: int = 1500,
    speech_below_peak_db: float = 35.0,
    min_pause_ms: int = 60,
    max_search_ms: int = 2500,
    preroll_ms: int = 30,
    fade_ms: int = 8,
) -> np.ndarray:
    """Remove a leading artifact and the "sss." lead-in marker.

    The TTS text is prefixed with :data:`LEAD_IN_MARKER` ("sss. "), which the
    engine renders as an artifact (if any) followed by a sibilant /s/ and a
    short pause before the real speech. We locate that first sibilant run by
    its high-frequency energy and zero-crossing rate, require a pause after it,
    and cut to just before the speech onset.

    If the marker is not found (or speech follows the sibilant with no pause),
    the audio is returned unchanged: this never guesses based on speech shape,
    so it cannot cut a first syllable.
    """
    frame_len = int(sample_rate * frame_ms / 1000)
    if frame_len == 0 or len(audio) < frame_len * 8:
        return audio

    max_analysis_ms = max_marker_start_ms + max_search_ms + frame_ms * 4
    analysis_samples = min(len(audio), int(sample_rate * max_analysis_ms / 1000))
    analysis = np.asarray(audio[:analysis_samples], dtype=np.float32)
    n_frames = len(analysis) // frame_len
    if n_frames < 8:
        return audio

    frames = analysis[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    db = 20.0 * np.log10(rms + 1e-12)
    peak_db = float(20.0 * np.log10(np.max(np.abs(analysis)) + 1e-12))
    speech_db = max(peak_db - speech_below_peak_db, -55.0)

    window = np.hanning(frame_len).astype(np.float32)
    freqs = np.fft.rfftfreq(frame_len, 1.0 / sample_rate)
    hf_mask = freqs >= 3000.0

    def _frame_features(i: int) -> tuple[float, float]:
        seg = frames[i]
        spec = np.abs(np.fft.rfft(seg * window)) ** 2
        total = float(spec.sum())
        hf = float(spec[hf_mask].sum() / (total + 1e-12)) if hf_mask.any() else 0.0
        zcr = float(np.mean(np.abs(np.diff(np.signbit(seg).astype(np.int8)))))
        return hf, zcr

    def _is_sibilant(i: int) -> bool:
        if db[i] < sibilant_min_db:
            return False
        hf, zcr = _frame_features(i)
        return hf >= sibilant_hf_ratio and zcr >= sibilant_zcr

    # 1) Find the first sibilant run (the "sss" marker). The artifact burst
    #    before it is low-frequency (hf ~0, low ZCR) and skipped.
    max_start_frames = min(n_frames, int(max_marker_start_ms / frame_ms))
    min_sibilant_frames = max(1, int(min_sibilant_ms / frame_ms))
    marker_start = -1
    marker_end = -1
    i = 0
    while i < max_start_frames:
        if _is_sibilant(i):
            j = i
            while j < n_frames and _is_sibilant(j):
                j += 1
            if j - i >= min_sibilant_frames:
                marker_start, marker_end = i, j
                break
            i = j
        else:
            i += 1
    if marker_start < 0:
        logger.debug("Lead marker: no sibilant found; leaving audio unchanged")
        return audio

    # 2) Require a pause after the marker, then find the speech onset.
    min_pause_frames = max(1, int(min_pause_ms / frame_ms))
    max_end_frame = min(n_frames, marker_end + int(max_search_ms / frame_ms))
    gap_start = -1
    gap_len = 0
    k = marker_end
    while k < max_end_frame:
        if db[k] < speech_db:
            run_start = k
            while k < max_end_frame and db[k] < speech_db:
                k += 1
            if k - run_start >= min_pause_frames:
                gap_start = run_start
                gap_len = k - run_start
                break
        else:
            k += 1
    if gap_start < 0:
        logger.debug("Lead marker: no pause after sibilant; leaving audio unchanged")
        return audio

    # First speech frame after the pause.
    speech_onset = -1
    for k in range(gap_start + gap_len, max_end_frame):
        if db[k] >= speech_db:
            speech_onset = k
            break
    if speech_onset < 0:
        logger.debug("Lead marker: no speech after marker; leaving audio unchanged")
        return audio

    # 3) Cut to just before speech onset, never into the marker sibilant.
    preroll_frames = max(0, int(preroll_ms / frame_ms))
    start_frame = max(marker_end, speech_onset - preroll_frames)
    start_sample = start_frame * frame_len
    if start_sample <= 0 or len(audio) - start_sample < frame_len:
        return audio

    trimmed = audio[start_sample:].copy()
    fade_samples = int(sample_rate * fade_ms / 1000)
    if fade_samples > 0 and len(trimmed) > fade_samples:
        fade = np.sin(np.linspace(0, np.pi / 2, fade_samples)) ** 2
        trimmed[:fade_samples] *= fade
    logger.debug(
        "Lead marker trimmed %.0f ms (sibilant %.0f-%.0f ms, speech at %.0f ms)",
        start_sample / sample_rate * 1000,
        marker_start * frame_ms,
        marker_end * frame_ms,
        speech_onset * frame_ms,
    )
    return trimmed


def build_trim_fn(engine: str) -> Optional[Callable[[np.ndarray, int], np.ndarray]]:
    """Build the trailing trim pipeline for an engine.

    Leading artifacts are removed by :func:`trim_leading_marker` when the
    engine gets the "sss." lead-in marker (see :data:`LEAD_MARKER_ENGINES`).
    No shape-based leading heuristic is applied: it could match real speech
    and cut the first syllable.
    """
    # Local import to avoid any import cycle with backends.
    from ..backends import engine_needs_trim

    if not engine_needs_trim(engine):
        return None
    return trim_tts_output


def preprocess_reference_audio(
    audio: np.ndarray,
    sample_rate: int,
    peak_target: float = 0.95,
    trim_top_db: float = 40.0,
    edge_padding_ms: int = 100,
) -> np.ndarray:
    """
    Clean up a reference-audio sample before validation/storage.

    Removes DC offset, trims leading/trailing silence, and caps the peak so a
    slightly-hot recording doesn't get rejected downstream as "clipping". The
    goal is to accept reasonable real-world recordings — not to repair badly
    distorted ones. True clipping artifacts inside the waveform can't be
    recovered by peak scaling and will still sound bad.

    Args:
        audio: Mono audio array.
        sample_rate: Sample rate of ``audio`` in Hz.
        peak_target: Peak amplitude cap in [0, 1]. Applied only if the input
            peak exceeds this value.
        trim_top_db: Silence threshold for edge trimming, in dB below peak.
            40 dB sits below normal speech dynamic range (≈30 dB) so soft
            trailing syllables are preserved, while still catching obvious
            leading/trailing silence. Lower values are more aggressive;
            librosa's own default is 60.
        edge_padding_ms: Milliseconds of padding to add back at each edge
            *only if* trimming shortened the waveform, so TTS engines have a
            brief silence to anchor on without ever making the output longer
            than the input.

    Returns:
        Preprocessed audio array (float32).
    """
    audio = audio.astype(np.float32, copy=False)

    if audio.size == 0:
        return audio

    audio = audio - float(np.mean(audio))

    trimmed, _ = librosa.effects.trim(audio, top_db=trim_top_db)
    if 0 < trimmed.size < audio.size:
        pad_each = int(sample_rate * edge_padding_ms / 1000)
        # Never pad past the original length — for near-max-duration uploads
        # an unconditional pad would push them over the 30 s ceiling and
        # trigger a spurious "too long" rejection.
        headroom = (audio.size - trimmed.size) // 2
        pad = min(pad_each, max(headroom, 0))
        if pad > 0:
            trimmed = np.pad(trimmed, (pad, pad), mode="constant")
        audio = trimmed

    peak = float(np.abs(audio).max())
    rms = float(np.sqrt(np.mean(audio**2)))
    if peak > peak_target and peak > 0:
        audio = audio * (peak_target / peak)
    elif 1e-4 < peak <= peak_target and 0 < rms < 0.05:
        # Boost quiet hardware recordings (e.g. unboosted WASAPI Exclusive Mode
        # 24-bit DMIC captures) toward -22 dBFS RMS without exceeding peak_target.
        gain = min(0.08 / rms, peak_target / peak, 40.0)
        if gain > 1.0:
            audio = np.clip(audio * gain, -peak_target, peak_target)

    return audio


REFERENCE_DURATION_TOLERANCE_SECONDS = 0.5
"""Slack allowed above ``max_duration``.

Container metadata, resampling and the frontend WebM-to-WAV conversion can
make a clip trimmed or recorded to exactly the limit decode a few hundred
milliseconds longer. Mirrors ``REFERENCE_AUDIO_TOLERANCE_SECONDS`` in
``app/src/lib/utils/referenceAudio.ts``.
"""


def validate_reference_audio(
    audio_path: str,
    min_duration: float = 2.0,
    max_duration: float = 30.0,
    min_rms: float = 0.01,
) -> Tuple[bool, Optional[str]]:
    """
    Validate reference audio for voice cloning.

    Args:
        audio_path: Path to audio file
        min_duration: Minimum duration in seconds
        max_duration: Maximum duration in seconds
        min_rms: Minimum RMS level

    Returns:
        Tuple of (is_valid, error_message)
    """
    result = validate_and_load_reference_audio(
        audio_path, min_duration, max_duration, min_rms
    )
    return (result[0], result[1])


def validate_and_load_reference_audio(
    audio_path: str,
    min_duration: float = 2.0,
    max_duration: float = 30.0,
    min_rms: float = 0.01,
) -> Tuple[bool, Optional[str], Optional[np.ndarray], Optional[int]]:
    """
    Validate and load reference audio in a single pass.

    Applies :func:`preprocess_reference_audio` before checks so that
    slightly-hot recordings aren't rejected as clipping. Duration and RMS
    checks run on the preprocessed waveform.

    Returns:
        Tuple of (is_valid, error_message, audio_array, sample_rate)
    """
    try:
        audio, sr = load_audio(audio_path)
        audio = preprocess_reference_audio(audio, sr)
        duration = len(audio) / sr

        if duration < min_duration:
            return False, f"Audio too short (minimum {min_duration} seconds)", None, None
        if duration > max_duration + REFERENCE_DURATION_TOLERANCE_SECONDS:
            return (
                False,
                f"Audio too long ({math.ceil(duration * 10 - 1e-9) / 10:.1f} s, maximum {max_duration:g} s)",
                None,
                None,
            )

        rms = np.sqrt(np.mean(audio**2))
        if rms < min_rms:
            return False, "Audio is too quiet or silent", None, None

        return True, None, audio, sr
    except Exception as e:
        return False, f"Error validating audio: {str(e)}", None, None
