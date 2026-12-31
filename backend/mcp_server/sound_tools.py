"""MCP tools for music, sound effects and model management."""

from __future__ import annotations

import asyncio
import base64
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal, Optional

from fastmcp import FastMCP

from .context import request_is_loopback
from .agent_tools import tool_error


def _read_reference(audio_base64: str | None, audio_path: str | None) -> str | None:
    if audio_base64 and audio_path:
        raise tool_error("Pass only one of `audio_base64` or `audio_path`.", code="invalid_request", param="audio_path")
    if audio_path:
        if not request_is_loopback():
            raise tool_error(
                "`audio_path` is only available to loopback callers — pass `audio_base64` instead.",
                code="invalid_request",
                param="audio_path",
            )
        path = Path(audio_path)
        if not path.is_absolute() or not path.is_file():
            raise tool_error(f"File not found: {audio_path}", code="invalid_request", param="audio_path")
        data = path.read_bytes()
        if len(data) > 25 * 1024 * 1024:
            raise tool_error("Reference audio exceeds the 25 MB limit.", code="invalid_request", param="audio_path")
        return base64.b64encode(data).decode("ascii")
    if audio_base64:
        return audio_base64
    return None


async def _create_generation(request_model) -> dict[str, Any]:
    from ..database import get_db
    from ..routes.sound import generate_sound

    db = next(get_db())
    try:
        result = await generate_sound(request_model, db)
        return result.model_dump(mode="json")
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        detail = getattr(exc, "detail", str(exc))
        raise tool_error(str(detail), code="sound_error", status="client_error" if status and status < 500 else "server_error") from exc
    finally:
        db.close()


def register_sound_tools(mcp: FastMCP) -> None:
    """Attach music, SFX and model-management tools to the MCP server."""

    @mcp.tool(
        name="voicebox_list_sound_engines",
        description=(
            "List music and sound-effect engines (MusicGen Small, MusicGen Melody, Stable Audio 3 Small-SFX) "
            "with download/load status, licence and maximum duration."
        ),
    )
    async def voicebox_list_sound_engines() -> dict[str, Any]:
        from ..routes.sound import list_sound_engines

        return (await list_sound_engines()).model_dump(mode="json")

    @mcp.tool(
        name="voicebox_list_models",
        description=(
            "List every registered model (TTS, STT, LLM, music, SFX) with engine, licence, "
            "downloaded/loaded status and size. Use with voicebox_load_model / voicebox_unload_model / voicebox_download_model."
        ),
    )
    async def voicebox_list_models() -> dict[str, Any]:
        from ..routes.models import get_model_status

        return (await get_model_status()).model_dump(mode="json")

    @mcp.tool(
        name="voicebox_load_model",
        description="Load a model into memory by its model_name from voicebox_list_models (unloads other heavy models as needed).",
    )
    async def voicebox_load_model(model_name: str) -> dict[str, Any]:
        from .. import models
        from ..routes.models import load_model

        try:
            return await load_model(models.ModelLoadRequest(model_name=model_name))
        except Exception as exc:
            detail = getattr(exc, "detail", str(exc))
            raise tool_error(str(detail), code="model_error", param="model_name") from exc

    @mcp.tool(
        name="voicebox_unload_model",
        description="Unload a model from GPU/CPU memory. Pass model_name from voicebox_list_models; omit it to unload everything.",
    )
    async def voicebox_unload_model(model_name: str | None = None) -> dict[str, Any]:
        from .. import models
        from ..routes.models import unload_model

        try:
            if model_name:
                return await unload_model(models.ModelLoadRequest(model_name=model_name))
            from ..backends import unload_all_loaded_models

            unloaded = unload_all_loaded_models()
            return {"message": "Models unloaded", "unloaded": unloaded}
        except Exception as exc:
            detail = getattr(exc, "detail", str(exc))
            raise tool_error(str(detail), code="model_error", param="model_name") from exc

    @mcp.tool(
        name="voicebox_download_model",
        description=(
            "Start downloading a model from its model_name in voicebox_list_models "
            "(e.g. whisper-turbo or stable-audio-3-small-sfx). Returns immediately; poll voicebox_list_models."
        ),
    )
    async def voicebox_download_model(model_name: str) -> dict[str, Any]:
        from .. import models
        from ..routes.models import trigger_model_download

        try:
            return await trigger_model_download(models.ModelDownloadRequest(model_name=model_name))
        except Exception as exc:
            detail = getattr(exc, "detail", str(exc))
            raise tool_error(str(detail), code="model_error", param="model_name") from exc

    @mcp.tool(
        name="voicebox_generate_music",
        description=(
            "Generate music from a text prompt. Engines: `musicgen` (fast text-to-music, up to 30s) or "
            "`musicgen_melody` (adds melody/reference conditioning; pass `audio_path` or `audio_base64`). "
            "Returns a generation id; poll voicebox_sound_status. Prompts work best in English."
        ),
    )
    async def voicebox_generate_music(
        prompt: str,
        duration: float = 8.0,
        engine: Literal["musicgen", "musicgen_melody"] = "musicgen",
        seed: int | None = None,
        guidance_scale: float = 3.0,
        temperature: float = 1.0,
        top_k: int = 250,
        top_p: float = 0.95,
        audio_base64: str | None = None,
        audio_path: str | None = None,
        reference_mode: Literal["melody", "continuation"] = "melody",
    ) -> dict[str, Any]:
        from .. import models

        reference = _read_reference(audio_base64, audio_path)
        request = models.SoundGenerateRequest(
            prompt=prompt,
            kind="music",
            engine=engine,
            duration=duration,
            seed=seed,
            guidance_scale=guidance_scale,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            reference_audio_base64=reference,
            reference_mode=reference_mode if engine == "musicgen_melody" else "continuation",
        )
        return await _create_generation(request)

    @mcp.tool(
        name="voicebox_generate_sfx",
        description=(
            "Generate a sound effect from a text prompt with Stable Audio 3 Small-SFX (up to 120s). "
            "Optional `audio_path`/`audio_base64` + `reference_mode` (`style` edits/restyles, "
            "`continuation` extends). Returns a generation id; poll voicebox_sound_status."
        ),
    )
    async def voicebox_generate_sfx(
        prompt: str,
        duration: float = 8.0,
        seed: int | None = None,
        steps: int = 8,
        cfg_scale: float = 1.0,
        audio_base64: str | None = None,
        audio_path: str | None = None,
        reference_mode: Literal["style", "continuation"] = "style",
        init_noise_level: float = 0.8,
    ) -> dict[str, Any]:
        from .. import models

        reference = _read_reference(audio_base64, audio_path)
        request = models.SoundGenerateRequest(
            prompt=prompt,
            kind="sfx",
            engine="stable_audio_sfx",
            duration=duration,
            seed=seed,
            steps=steps,
            cfg_scale=cfg_scale,
            reference_audio_base64=reference,
            reference_mode=reference_mode,
            init_noise_level=init_noise_level,
        )
        return await _create_generation(request)

    @mcp.tool(
        name="voicebox_sound_status",
        description="Get a music/SFX generation's status, error, duration and queue position by id.",
    )
    async def voicebox_sound_status(generation_id: str) -> dict[str, Any]:
        from ..database import SoundGeneration as DBSoundGeneration, get_db
        from ..routes.sound import _serialize

        db = next(get_db())
        try:
            row = db.query(DBSoundGeneration).filter_by(id=generation_id).first()
            if not row:
                raise tool_error(f"Sound generation not found: {generation_id}", code="not_found", param="generation_id")
            return _serialize(row).model_dump(mode="json")
        finally:
            db.close()

    @mcp.tool(
        name="voicebox_sound_cancel",
        description="Cancel a queued or running music/SFX generation.",
    )
    async def voicebox_sound_cancel(generation_id: str) -> dict[str, Any]:
        from ..database import get_db
        from ..routes.sound import cancel_sound_generation

        db = next(get_db())
        try:
            return (await cancel_sound_generation(generation_id, db)).model_dump(mode="json")
        except Exception as exc:
            detail = getattr(exc, "detail", str(exc))
            raise tool_error(str(detail), code="not_found", param="generation_id") from exc
        finally:
            db.close()

    @mcp.tool(
        name="voicebox_list_sound_generations",
        description="List recent music/SFX generations, newest first, optionally filtered by kind (`music` or `sfx`).",
    )
    async def voicebox_list_sound_generations(
        kind: Literal["music", "sfx"] | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        from ..database import SoundGeneration as DBSoundGeneration, get_db
        from ..routes.sound import _serialize

        db = next(get_db())
        try:
            query = db.query(DBSoundGeneration)
            if kind:
                query = query.filter(DBSoundGeneration.kind == kind)
            rows = query.order_by(DBSoundGeneration.created_at.desc()).limit(max(1, min(limit, 100))).all()
            return {"generations": [_serialize(r).model_dump(mode="json") for r in rows]}
        finally:
            db.close()

    @mcp.tool(
        name="voicebox_export_sound",
        description=(
            "Export a completed music/SFX generation as WAV or MP3. Returns the stored path/size; "
            "if `output_path` is given (loopback only) it writes/copies the file there."
        ),
    )
    async def voicebox_export_sound(
        generation_id: str,
        format: Literal["wav", "mp3"] = "wav",  # noqa: A002
        output_path: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        from .. import config
        from ..database import SoundGeneration as DBSoundGeneration, get_db
        from ..utils.ffmpeg import encode_audio

        db = next(get_db())
        try:
            row = db.query(DBSoundGeneration).filter_by(id=generation_id).first()
            if not row:
                raise tool_error(f"Sound generation not found: {generation_id}", code="not_found", param="generation_id")
            if not row.audio_path:
                raise tool_error("Audio is not ready", code="not_ready", param="generation_id")
            audio_path = config.resolve_storage_path(row.audio_path)
            if audio_path is None or not audio_path.is_file():
                raise tool_error("Audio file not found", code="not_found", param="generation_id")
        finally:
            db.close()

        if output_path is None:
            return {
                "id": generation_id,
                "format": format,
                "path": str(audio_path),
                "size": audio_path.stat().st_size,
            }
        if not request_is_loopback():
            raise tool_error("`output_path` is only available to loopback callers.", code="invalid_request", param="output_path")
        dest = Path(output_path)
        if not dest.is_absolute():
            raise tool_error("`output_path` must be absolute.", code="invalid_request", param="output_path")
        if dest.exists() and not overwrite:
            raise tool_error(f"File exists: {dest} (pass overwrite=true)", code="file_exists", param="output_path")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if format == "wav":
            shutil.copyfile(audio_path, dest)
        else:
            fd, tmp = tempfile.mkstemp(suffix=".mp3")
            os.close(fd)
            try:
                await asyncio.to_thread(encode_audio, audio_path, Path(tmp), "mp3")
                shutil.move(tmp, dest)
            finally:
                Path(tmp).unlink(missing_ok=True)
        return {"id": generation_id, "format": format, "path": str(dest), "size": dest.stat().st_size}
