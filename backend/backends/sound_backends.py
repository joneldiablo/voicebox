"""Music and sound-effect generation backends.

Engines:
  - musicgen: MusicGen Small (text -> music, optional audio prompt/continuation)
  - musicgen_melody: MusicGen Melody (text + reference melody -> music)
  - stable_audio_sfx: Stable Audio 3 Small-SFX (text -> sound effects, audio edit)

These models live beside the TTS engines in the Models page but are kept out
of the TTS engine/profile system. The generation service owns GPU arbitration:
before loading one of these, it unloads the TTS/STT/LLM models, and the TTS
loaders unload these backends in turn.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from . import TTSBackend  # noqa: F401  (ensures backends package is initialised)
from .base import empty_device_cache, get_torch_device, is_model_cached

logger = logging.getLogger("voicebox.sound")


def _load_reference_audio(path: str, sample_rate: int, mono: bool = True) -> np.ndarray:
    import librosa

    audio, _ = librosa.load(path, sr=sample_rate, mono=mono)
    return np.asarray(audio, dtype=np.float32)


class _MusicGenBase:
    """Shared loading/generation for MusicGen checkpoints via transformers."""

    repo_id = ""
    model_cls_name = ""
    model_label = "MusicGen"
    default_sample_rate = 32000

    def __init__(self):
        self.model = None
        self.processor = None
        self.device: Optional[str] = None
        self.sample_rate = self.default_sample_rate
        self._model_load_lock = asyncio.Lock()

    def _get_device(self) -> str:
        return get_torch_device(allow_xpu=True, allow_directml=True)

    def is_loaded(self) -> bool:
        return self.model is not None

    def _is_model_cached(self, model_size: Optional[str] = None) -> bool:
        return is_model_cached(self.repo_id)

    async def load_model_async(self, model_size: Optional[str] = None) -> None:
        if self.model is not None:
            return
        async with self._model_load_lock:
            if self.model is not None:
                return
            await asyncio.to_thread(self._load_model_sync)

    load_model = load_model_async

    def _load_model_sync(self) -> None:
        import transformers
        from transformers import AutoProcessor

        device = self._get_device()
        self.device = device
        dtype = torch.float16 if device in ("cuda", "xpu", "mps") else torch.float32
        logger.info("Loading %s (%s) on %s...", self.model_label, self.repo_id, device)
        cls = getattr(transformers, self.model_cls_name)
        self.processor = AutoProcessor.from_pretrained(self.repo_id)
        self.model = cls.from_pretrained(self.repo_id, torch_dtype=dtype).to(device).eval()
        self.sample_rate = int(getattr(self.model.config.audio_encoder, "sampling_rate", self.default_sample_rate))
        logger.info("%s loaded (sample rate %d)", self.model_label, self.sample_rate)

    def unload_model(self) -> None:
        if self.model is not None:
            device = self.device or "cpu"
            del self.model
            del self.processor
            self.model = None
            self.processor = None
            self.device = None
            try:
                empty_device_cache(device)
            except Exception:
                pass
            logger.info("%s unloaded", self.model_label)

    async def generate(
        self,
        text: str,
        duration: float = 8.0,
        seed: Optional[int] = None,
        guidance_scale: float = 3.0,
        temperature: float = 1.0,
        top_k: int = 250,
        top_p: float = 0.95,
        reference_audio_path: Optional[str] = None,
        **kwargs,
    ) -> tuple[np.ndarray, int]:
        await self.load_model_async()
        duration = max(1.0, min(float(duration), 30.0))

        def _run() -> np.ndarray:
            if seed is not None:
                torch.manual_seed(int(seed))
                if self.device == "cuda":
                    torch.cuda.manual_seed(int(seed))
            processor_kwargs: dict = {"text": [text], "padding": True, "return_tensors": "pt"}
            if reference_audio_path:
                ref = _load_reference_audio(reference_audio_path, self.sample_rate, mono=True)
                processor_kwargs.update({"audio": ref, "sampling_rate": self.sample_rate})
            inputs = self.processor(**processor_kwargs)
            moved = {}
            for key, value in inputs.items():
                if torch.is_tensor(value):
                    if value.is_floating_point():
                        moved[key] = value.to(device=self.device, dtype=self.model.dtype)
                    else:
                        moved[key] = value.to(self.device)
                else:
                    moved[key] = value
            max_new_tokens = max(1, int(round(duration * 50)))
            with torch.inference_mode():
                out = self.model.generate(
                    **moved,
                    do_sample=True,
                    guidance_scale=float(guidance_scale),
                    temperature=float(temperature),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    max_new_tokens=max_new_tokens,
                )
            audio = out[0].detach().cpu().float().numpy()
            # (channels, samples) -> (samples,) for mono / (samples, channels)
            if audio.ndim == 2:
                if audio.shape[0] == 1:
                    audio = audio[0]
                else:
                    audio = audio.T
            return np.asarray(audio, dtype=np.float32)

        audio = await asyncio.to_thread(_run)
        return audio, self.sample_rate


class MusicGenBackend(_MusicGenBase):
    repo_id = "facebook/musicgen-small"
    model_cls_name = "MusicgenForConditionalGeneration"
    model_label = "MusicGen Small"


class MusicGenMelodyBackend(_MusicGenBase):
    repo_id = "facebook/musicgen-melody"
    model_cls_name = "MusicgenMelodyForConditionalGeneration"
    model_label = "MusicGen Melody"


class StableAudioSFXBackend:
    """Stable Audio 3 Small-SFX (text-to-audio, audio editing, continuation)."""

    repo_id = "cocktailpeanut/stable-audio-3-small-sfx"
    model_label = "Stable Audio 3 Small-SFX"
    sample_rate = 44100

    def __init__(self):
        self._model = None
        self.device: Optional[str] = None
        self.model_half = False
        self._model_load_lock = asyncio.Lock()

    def _get_device(self) -> str:
        return get_torch_device(allow_xpu=True, allow_directml=True)

    def is_loaded(self) -> bool:
        return self._model is not None

    def _is_model_cached(self, model_size: Optional[str] = None) -> bool:
        from huggingface_hub import try_to_load_from_cache

        for filename in ("model_config.json", "model.safetensors"):
            cached = try_to_load_from_cache(self.repo_id, filename)
            if not isinstance(cached, str) or not Path(cached).exists():
                return False
        return True

    def _snapshot_dir(self) -> Path:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(self.repo_id, "model_config.json")
        if isinstance(cached, str):
            return Path(cached).parent
        raise RuntimeError(
            f"Stable Audio 3 Small-SFX is not downloaded yet ({self.repo_id}). "
            "Download it from Models or POST /models/download."
        )

    async def load_model_async(self, model_size: Optional[str] = None) -> None:
        if self._model is not None:
            return
        async with self._model_load_lock:
            if self._model is not None:
                return
            await asyncio.to_thread(self._load_model_sync)

    load_model = load_model_async

    def _load_model_sync(self) -> None:
        vendor_dir = Path(__file__).resolve().parent.parent / "vendor"
        if str(vendor_dir) not in sys.path:
            sys.path.insert(0, str(vendor_dir))
        from stable_audio_3.loading_utils import load_diffusion_cond
        from stable_audio_3.model import StableAudioModel

        snapshot = self._snapshot_dir()
        config_path = snapshot / "model_config.json"
        ckpt_path = snapshot / "model.safetensors"
        with open(config_path, encoding="utf-8") as fh:
            model_config = json.load(fh)

        # Make the text conditioner load T5Gemma from our local snapshot instead
        # of resolving the repo id over the network.
        for cond in model_config.get("model", {}).get("conditioning", {}).get("configs", []):
            if cond.get("type") == "t5gemma":
                cond.setdefault("config", {})["repo_id"] = str(snapshot)

        device = str(self._get_device())
        half = device == "cuda"
        self.device = device
        self.model_half = half
        logger.info("Loading %s on %s...", self.model_label, device)
        t0 = time.monotonic()
        model = load_diffusion_cond(model_config, str(ckpt_path), device=device, model_half=half)
        self._model = StableAudioModel(model, model_config, device, half)
        logger.info("%s loaded on %s in %.1fs", self.model_label, device, time.monotonic() - t0)

    def unload_model(self) -> None:
        if self._model is not None:
            device = self.device or "cpu"
            del self._model
            self._model = None
            self.device = None
            try:
                empty_device_cache(device)
            except Exception:
                pass
            logger.info("%s unloaded", self.model_label)

    async def generate(
        self,
        text: str,
        duration: float = 8.0,
        seed: Optional[int] = None,
        steps: int = 8,
        cfg_scale: float = 1.0,
        reference_audio_path: Optional[str] = None,
        reference_mode: str = "style",
        init_noise_level: float = 0.8,
        **kwargs,
    ) -> tuple[np.ndarray, int]:
        await self.load_model_async()
        duration = max(1.0, min(float(duration), 120.0))

        def _run() -> np.ndarray:
            init_audio = None
            inpaint_audio = None
            inpaint_start = None
            inpaint_end = None
            if reference_audio_path:
                import librosa

                wav, sr = librosa.load(reference_audio_path, sr=self.sample_rate, mono=False)
                wav = np.asarray(wav, dtype=np.float32)
                if wav.ndim == 1:
                    wav = wav[np.newaxis, :]
                ref_tensor = torch.from_numpy(wav)  # (channels, samples)
                if reference_mode == "continuation":
                    ref_secs = ref_tensor.shape[-1] / self.sample_rate
                    inpaint_audio = (self.sample_rate, ref_tensor)
                    inpaint_start = ref_secs
                    inpaint_end = max(float(duration), ref_secs)
                else:
                    init_audio = (self.sample_rate, ref_tensor)
            gen_kwargs: dict = {}
            if init_audio is not None:
                gen_kwargs["init_audio"] = init_audio
                gen_kwargs["init_noise_level"] = float(init_noise_level)
            if inpaint_audio is not None:
                gen_kwargs["inpaint_audio"] = inpaint_audio
                gen_kwargs["inpaint_mask_start_seconds"] = inpaint_start
                gen_kwargs["inpaint_mask_end_seconds"] = inpaint_end
            out = self._model.generate(
                prompt=text,
                duration=float(duration),
                steps=max(1, int(steps)),
                cfg_scale=float(cfg_scale),
                seed=int(seed) if seed is not None else -1,
                chunked_decode=True,
                **gen_kwargs,
            )
            # [batch, channels, samples] -> (samples, channels)
            audio = out[0].detach().cpu().float().numpy()
            if audio.ndim == 2:
                audio = audio.T
            return np.asarray(audio, dtype=np.float32)

        audio = await asyncio.to_thread(_run)
        return audio, self.sample_rate


SOUND_BACKENDS = {
    "musicgen": MusicGenBackend,
    "musicgen_melody": MusicGenMelodyBackend,
    "stable_audio_sfx": StableAudioSFXBackend,
}
