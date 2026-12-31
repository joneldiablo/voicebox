"""Background runner for music and sound-effect generations."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from .. import config
from ..backends import (
    get_sound_backend_for_engine,
    unload_all_loaded_models,
    unload_sound_models,
)
from ..database import SoundGeneration as DBSoundGeneration, get_db
from ..utils.audio import save_audio

logger = logging.getLogger("voicebox.sound-service")


def _cleanup_reference(generation) -> None:
    params = generation.params or {}
    ref_path = params.get("reference_audio_path")
    if ref_path:
        try:
            Path(ref_path).unlink(missing_ok=True)
        except OSError:
            pass


async def run_sound_generation(generation_id: str) -> None:
    """Load the model (unloading TTS first), generate audio and persist it."""
    db = next(get_db())
    started = time.monotonic()
    try:
        generation = db.query(DBSoundGeneration).filter_by(id=generation_id).first()
        if generation is None:
            return

        generation.status = "loading_model"
        db.commit()

        backend = get_sound_backend_for_engine(generation.engine)

        # Decision #5: one heavy model at a time. Unload TTS/STT/LLM before
        # loading MusicGen/Stable Audio; the TTS loaders unload sound backends
        # in turn.
        try:
            await asyncio.to_thread(unload_all_loaded_models, include_sound=False)
            await asyncio.to_thread(unload_sound_models, generation.engine)
        except Exception as exc:
            logger.warning("Could not unload other models before sound generation: %s", exc)

        await backend.load_model_async(None)

        generation.status = "generating"
        db.commit()

        params = dict(generation.params or {})
        gen_kwargs = {
            "duration": generation.duration or 8.0,
            "seed": generation.seed,
            "reference_audio_path": params.get("reference_audio_path"),
        }
        for key in (
            "steps",
            "cfg_scale",
            "guidance_scale",
            "temperature",
            "top_k",
            "top_p",
            "reference_mode",
            "init_noise_level",
        ):
            if key in params and params[key] is not None:
                gen_kwargs[key] = params[key]

        audio, sample_rate = await backend.generate(generation.prompt, **gen_kwargs)

        output_path = config.get_sounds_dir() / f"{generation.id}.wav"
        save_audio(audio, str(output_path), sample_rate)

        samples = audio.shape[0] if getattr(audio, "ndim", 1) >= 1 else 0
        generation.audio_path = config.to_storage_path(output_path)
        generation.sample_rate = int(sample_rate)
        generation.duration = float(samples) / float(sample_rate) if sample_rate else generation.duration
        generation.generation_seconds = time.monotonic() - started
        generation.status = "completed"
        generation.error = None
        db.commit()
        _cleanup_reference(generation)

    except asyncio.CancelledError:
        try:
            row = db.query(DBSoundGeneration).filter_by(id=generation_id).first()
            if row and row.status not in ("completed", "failed"):
                row.status = "cancelled"
                row.error = "Cancelled"
                db.commit()
        except Exception:
            pass
        raise
    except Exception as exc:
        logger.exception("Sound generation %s failed", generation_id)
        try:
            row = db.query(DBSoundGeneration).filter_by(id=generation_id).first()
            if row:
                row.status = "failed"
                row.error = str(exc)
                db.commit()
        except Exception:
            pass
    finally:
        db.close()
