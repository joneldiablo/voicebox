#!/usr/bin/env python3
"""Genera audio con el backend OpenVoice V2 de voicebox.

Uso:
    python scripts/baal_legion.py <profile_id> <sample_wav|MULTI> <texto> <salida.wav>

Si <sample_wav> es 'MULTI', concatena todos los .wav del directorio del perfil
(en el directorio de datos de voicebox; por defecto <repo>/data).
"""
import asyncio
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import soundfile as sf  # noqa: E402

from backend.backends import get_tts_backend_for_engine  # noqa: E402


def _profile_dir(profile_id: str) -> Path:
    data_dir = Path(os.environ.get("VOICEBOX_DATA_DIR", REPO_ROOT / "data"))
    return data_dir / "profiles" / profile_id


async def main():
    if len(sys.argv) != 5:
        print(__doc__.strip(), file=sys.stderr)
        return 1
    profile_id, sample_arg, text, out_path = sys.argv[1:]

    backend = get_tts_backend_for_engine("openvoice")
    await backend.load_model()

    # Resolver audio(s) de referencia y extraer SE directamente sin VAD
    # (ref_enc de OpenVoice; los samples de perfil ya son voz limpia).
    if sample_arg == "MULTI":
        prof_dir = _profile_dir(profile_id)
        if not prof_dir.is_dir():
            print(f"No existe el directorio del perfil: {prof_dir}", file=sys.stderr)
            return 1
        refs = sorted(str(p) for p in prof_dir.glob("*.wav"))
        if not refs:
            print(f"No hay .wav de referencia en: {prof_dir}", file=sys.stderr)
            return 1
    else:
        refs = [sample_arg]

    print(f"[{profile_id}] extrayendo SE de {refs} ...", flush=True)
    converter = backend._tone_color_converter
    target_se = converter.extract_se(refs, se_save_path=None)
    print(f"[{profile_id}] SE listo. Generando...", flush=True)
    voice_prompt = {"target_se": target_se}
    audio, sr = await backend.generate(text, voice_prompt, language="es")
    sf.write(out_path, audio, sr)
    print(f"[{profile_id}] OK -> {out_path} ({sr}Hz, {len(audio)/sr:.2f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
