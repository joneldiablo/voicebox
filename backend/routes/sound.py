"""Music and sound-effect generation endpoints."""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import os
import tempfile
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from .. import config, models
from ..backends import (
    SOUND_ENGINES,
    get_model_config,
    get_sound_backend_for_engine,
    get_sound_model_configs,
    licence_allows_commercial_use,
)
from ..database import SoundGeneration as DBSoundGeneration, get_db
from ..services.sound import run_sound_generation
from ..services.task_queue import cancel_generation, enqueue_generation, get_queue_position
from ..utils.ffmpeg import encode_audio
from ..utils.http import safe_content_disposition

logger = logging.getLogger("voicebox.sound-routes")

router = APIRouter(prefix="/sound", tags=["sound"])

_ENGINE_KINDS = {
    "musicgen": "music",
    "musicgen_melody": "music",
    "stable_audio_sfx": "sfx",
}
_MAX_DURATION = {"music": 30.0, "sfx": 120.0}
_EXPORT_MIME = {"wav": "audio/wav", "mp3": "audio/mpeg"}
_MAX_REFERENCE_BYTES = 25 * 1024 * 1024


def _engine_default(kind: str) -> str:
    return "stable_audio_sfx" if kind == "sfx" else "musicgen"


def _resolve_engine(kind: str, engine: Optional[str]) -> str:
    resolved = engine or _engine_default(kind)
    if resolved not in SOUND_ENGINES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown sound engine: {resolved}. Available: {', '.join(SOUND_ENGINES)}",
        )
    if _ENGINE_KINDS.get(resolved) != kind:
        expected = "music" if _ENGINE_KINDS.get(resolved) == "music" else "sfx"
        raise HTTPException(
            status_code=400,
            detail=f"Engine '{resolved}' generates {expected}, not {kind}. "
            f"Choose a {kind} engine from: {', '.join(e for e, k in _ENGINE_KINDS.items() if k == kind)}.",
        )
    return resolved


def _serialize(row: DBSoundGeneration) -> models.SoundGenerationResponse:
    queue_position = None
    if row.status in ("queued", "loading_model", "generating"):
        try:
            queue_position = get_queue_position(row.id)
        except Exception:
            queue_position = None
    return models.SoundGenerationResponse(
        id=row.id,
        kind=row.kind,
        prompt=row.prompt,
        engine=row.engine,
        model_name=row.model_name,
        status=row.status,
        audio_path=row.audio_path,
        duration=row.duration,
        sample_rate=row.sample_rate,
        seed=row.seed,
        params=row.params or {},
        error=row.error,
        generation_seconds=row.generation_seconds,
        created_at=row.created_at,
        queue_position=queue_position,
    )


@router.get("/engines", response_model=models.SoundEngineListResponse)
async def list_sound_engines():
    """Music/SFX engines with their models and local download/load status."""
    configs = get_sound_model_configs()
    engines: list[models.SoundEngineInfo] = []
    for engine, display_name in SOUND_ENGINES.items():
        entry_models = []
        for cfg in (c for c in configs if c.engine == engine):
            backend = get_sound_backend_for_engine(engine)
            try:
                downloaded = bool(backend._is_model_cached(None))  # type: ignore[attr-defined]
            except Exception:
                downloaded = False
            entry_models.append(
                models.SoundEngineModel(
                    model_name=cfg.model_name,
                    display_name=cfg.display_name,
                    licence=cfg.licence or None,
                    commercial_use=licence_allows_commercial_use(cfg.licence),
                    downloaded=downloaded,
                    loaded=bool(backend.is_loaded()),
                    max_duration=_MAX_DURATION[_ENGINE_KINDS[engine]],
                    size_mb=cfg.size_mb,
                )
            )
        engines.append(
            models.SoundEngineInfo(engine=engine, display_name=display_name, models=entry_models)
        )
    return models.SoundEngineListResponse(engines=engines)


@router.post("/generate", response_model=models.SoundGenerationResponse)
async def generate_sound(
    data: models.SoundGenerateRequest,
    db: Session = Depends(get_db),
):
    """Queue a music or sound-effect generation."""
    prompt = data.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    engine = _resolve_engine(data.kind, data.engine)
    max_duration = _MAX_DURATION[data.kind]
    if data.duration > max_duration:
        raise HTTPException(
            status_code=400,
            detail=f"{data.kind} duration is at most {max_duration:.0f} seconds for this engine "
            f"(requested {data.duration:g}s).",
        )
    cfg = get_model_config(next(c.model_name for c in get_sound_model_configs() if c.engine == engine))
    if cfg is None:
        raise HTTPException(status_code=500, detail=f"No model config registered for engine {engine}")

    params = {
        "steps": data.steps,
        "cfg_scale": data.cfg_scale,
        "guidance_scale": data.guidance_scale,
        "temperature": data.temperature,
        "top_k": data.top_k,
        "top_p": data.top_p,
        "reference_mode": data.reference_mode,
        "init_noise_level": data.init_noise_level,
    }

    if engine == "musicgen_melody" and not data.reference_audio_base64:
        raise HTTPException(
            status_code=400,
            detail="MusicGen Melody needs a reference audio clip. Upload one or use engine 'musicgen' for text-only music.",
        )

    generation_id = str(uuid.uuid4())
    if data.reference_audio_base64:
        try:
            raw = base64.b64decode(data.reference_audio_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail="reference_audio_base64 is not valid base64") from exc
        if len(raw) > _MAX_REFERENCE_BYTES:
            raise HTTPException(status_code=400, detail="Reference audio exceeds the 25 MB limit")
        refs_dir = config.get_sounds_dir() / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        ref_path = refs_dir / f"{generation_id}.audio"
        ref_path.write_bytes(raw)
        params["reference_audio_path"] = str(ref_path)

    row = DBSoundGeneration(
        id=generation_id,
        kind=data.kind,
        prompt=prompt,
        engine=engine,
        model_name=cfg.model_name,
        duration=data.duration,
        seed=data.seed,
        params=params,
        status="queued",
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    enqueue_generation(generation_id, run_sound_generation(generation_id))
    return _serialize(row)


@router.get("/generations", response_model=models.SoundGenerationListResponse)
async def list_sound_generations(
    kind: Optional[str] = Query(None, pattern="^(music|sfx)$"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    query = db.query(DBSoundGeneration)
    if kind:
        query = query.filter(DBSoundGeneration.kind == kind)
    rows = (
        query.order_by(DBSoundGeneration.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return models.SoundGenerationListResponse(generations=[_serialize(r) for r in rows])


@router.get("/generations/{generation_id}", response_model=models.SoundGenerationResponse)
async def get_sound_generation(generation_id: str, db: Session = Depends(get_db)):
    row = db.query(DBSoundGeneration).filter_by(id=generation_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Sound generation not found")
    return _serialize(row)


@router.post("/generations/{generation_id}/cancel", response_model=models.SoundGenerationResponse)
async def cancel_sound_generation(generation_id: str, db: Session = Depends(get_db)):
    row = db.query(DBSoundGeneration).filter_by(id=generation_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Sound generation not found")
    if row.status in ("completed", "failed", "cancelled"):
        return _serialize(row)
    cancel_generation(generation_id)
    row.status = "cancelled"
    row.error = "Cancelled"
    db.commit()
    db.refresh(row)
    return _serialize(row)


@router.delete("/generations/{generation_id}")
async def delete_sound_generation(generation_id: str, db: Session = Depends(get_db)):
    row = db.query(DBSoundGeneration).filter_by(id=generation_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Sound generation not found")
    if row.status in ("queued", "loading_model", "generating"):
        cancel_generation(generation_id)
    if row.audio_path:
        path = config.resolve_storage_path(row.audio_path)
        if path and path.is_file():
            try:
                path.unlink()
            except OSError:
                pass
    ref_path = (row.params or {}).get("reference_audio_path")
    if ref_path:
        try:
            Path(ref_path).unlink(missing_ok=True)
        except OSError:
            pass
    db.delete(row)
    db.commit()
    return {"message": "Sound generation deleted"}


def _ready_audio_path(row: DBSoundGeneration) -> Path:
    if not row.audio_path:
        if row.status == "failed":
            raise HTTPException(status_code=404, detail="Generation failed; no audio available")
        raise HTTPException(status_code=404, detail="Audio not ready yet")
    audio_path = config.resolve_storage_path(row.audio_path)
    if audio_path is None or not audio_path.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found")
    return audio_path


@router.get("/generations/{generation_id}/audio")
async def get_sound_audio(generation_id: str, db: Session = Depends(get_db)):
    row = db.query(DBSoundGeneration).filter_by(id=generation_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Sound generation not found")
    audio_path = _ready_audio_path(row)
    return FileResponse(
        audio_path,
        media_type="audio/wav",
        filename=f"sound_{generation_id[:8]}.wav",
    )


@router.get("/generations/{generation_id}/export-audio")
async def export_sound_audio(
    generation_id: str,
    format_: str = Query("wav", alias="format"),
    db: Session = Depends(get_db),
):
    fmt = (format_ or "wav").lower()
    if fmt not in _EXPORT_MIME:
        raise HTTPException(status_code=400, detail=f"Unsupported format: {format_}")
    row = db.query(DBSoundGeneration).filter_by(id=generation_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Sound generation not found")
    audio_path = _ready_audio_path(row)
    safe = "".join(c for c in row.prompt[:30] if c.isalnum() or c in (" ", "-", "_")).strip() or "sound"
    filename = f"{safe}-{generation_id[:8]}.{fmt}"
    headers = {"Content-Disposition": safe_content_disposition("attachment", filename)}
    if fmt == "wav":
        return FileResponse(audio_path, media_type="audio/wav", headers=headers)
    fd, tmp_name = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        await asyncio.to_thread(encode_audio, audio_path, tmp_path, fmt)
        data = tmp_path.read_bytes()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
    return Response(content=data, media_type=_EXPORT_MIME[fmt], headers=headers)
