"""Módulo de áudio: ambiente imobiliário gerado localmente (sem API).

Estratégia:
1. **AudioGen (AudioCraft)** se instalado — texto-para-áudio open-source.
2. **Síntese procedural (numpy)** — fallback imediato e leve:
   - brisa: ruído filtrado suave (vento)
   - lounge: acorde de pad + piano simples
   - passos: impulsos ritmados + ruído de sala
   - silencio: silêncio

O áudio é gerado em WAV e depois fundido ao MP4 com ffmpeg.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SAMPLE_RATE = 44100


def _normalize(audio: np.ndarray, peak: float = 0.85) -> np.ndarray:
    m = np.max(np.abs(audio)) + 1e-9
    return (audio / m * peak).astype(np.float32)


def _save_wav(audio: np.ndarray, path: str | Path, sr: int = SAMPLE_RATE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # WAV PCM 16-bit via stdlib (sem dependências extra)
    import wave

    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _brisa(duration: float) -> np.ndarray:
    """Vento suave: ruído branco com envelope lento + filtro passa-baixo."""
    n = int(duration * SAMPLE_RATE)
    noise = np.random.default_rng(7).standard_normal(n)
    # Filtro passa-baixo simples (média móvel)
    kernel = np.ones(400) / 400
    wind = np.convolve(noise, kernel, mode="same")
    t = np.linspace(0, 1, n)
    envelope = 0.6 + 0.4 * np.sin(2 * np.pi * 0.15 * t * duration)
    return wind * envelope * 0.9


def _lounge(duration: float) -> np.ndarray:
    """Pad relaxante: acorde Cmaj7 com harmónicos + melodia piano subtil."""
    n = int(duration * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    freqs = [261.63, 329.63, 392.00, 493.88]  # C E G B
    pad = np.zeros(n)
    for f in freqs:
        pad += np.sin(2 * np.pi * f * t) * 0.18
        pad += np.sin(2 * np.pi * f * 2 * t) * 0.05
    # Melodia simples (notas a cada 1.2s)
    melody_notes = [523.25, 587.33, 659.25, 783.99, 659.25, 587.33]
    melody = np.zeros(n)
    for i, f in enumerate(melody_notes):
        start = int(i * 1.2 * SAMPLE_RATE)
        length = int(1.0 * SAMPLE_RATE)
        if start + length > n:
            break
        tt = np.arange(length) / SAMPLE_RATE
        env = np.exp(-3 * tt)
        melody[start:start + length] += np.sin(2 * np.pi * f * tt) * env * 0.25
    # Fade in/out
    fade = int(0.5 * SAMPLE_RATE)
    pad[:fade] *= np.linspace(0, 1, fade)
    pad[-fade:] *= np.linspace(1, 0, fade)
    melody[:fade] *= np.linspace(0, 1, fade)
    melody[-fade:] *= np.linspace(1, 0, fade)
    return pad + melody


def _passos(duration: float) -> np.ndarray:
    """Passos ritmados + ruído ambiente de sala."""
    n = int(duration * SAMPLE_RATE)
    audio = np.random.default_rng(3).standard_normal(n) * 0.03  # sala
    # Passos a cada ~0.55s
    step_interval = 0.55
    num_steps = int(duration / step_interval)
    for i in range(num_steps):
        start = int(i * step_interval * SAMPLE_RATE)
        length = int(0.09 * SAMPLE_RATE)
        if start + length > n:
            break
        tt = np.arange(length) / SAMPLE_RATE
        thump = np.sin(2 * np.pi * 90 * tt) * np.exp(-40 * tt) * 0.7
        click = np.random.default_rng(i).standard_normal(length) * np.exp(-80 * tt) * 0.3
        audio[start:start + length] += thump + click
    return audio


def generate_ambient_audio(
    style: str,
    duration: float,
    output_path: str | Path | None = None,
    volume: float = 0.7,
) -> Path:
    """Gera o WAV de ambiente. Tenta AudioGen; senão usa síntese local."""
    from utils import unique_output_path

    if style == "silencio":
        audio = np.zeros(int(duration * SAMPLE_RATE), dtype=np.float32)
    else:
        audio = None
        # 1) Tentar AudioGen (opcional, pesado)
        try:
            from audiocraft.models import AudioGen  # type: ignore

            model = AudioGen.from_pretrained("facebook/audiogen-medium")
            descriptions = {
                "brisa": "gentle breeze, soft wind, peaceful nature ambience",
                "lounge": "relaxing lounge music, soft piano, cozy cafe ambience",
                "passos": "footsteps on wooden floor, indoor room tone, quiet house",
            }
            model.set_generation_params(duration=duration)
            wav = model.generate(descriptions.get(style, "ambient room tone"))[0]
            audio = wav[0].numpy()
        except Exception:
            audio = None

        # 2) Fallback procedural
        if audio is None:
            if style == "lounge":
                audio = _lounge(duration)
            elif style == "passos":
                audio = _passos(duration)
            else:  # brisa (default)
                audio = _brisa(duration)

    audio = _normalize(np.asarray(audio, dtype=np.float32)) * float(volume)
    out = output_path or unique_output_path(stem=f"audio_{style}", suffix=".wav")
    return _save_wav(audio, out)


def add_audio_to_video(
    video_path: str | Path,
    style: str,
    duration: float,
    volume: float = 0.7,
) -> Path:
    """Gera o áudio e funde ao vídeo, devolvendo o MP4 final com som."""
    from utils import mux_audio, unique_output_path

    if style == "silencio":
        return Path(video_path)

    audio_path = generate_ambient_audio(style, duration, volume=volume)
    final = unique_output_path(stem="imovel_final")
    mux_audio(video_path, audio_path, final)
    return final


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Gerar áudio ambiente")
    p.add_argument("--style", default="brisa", choices=["brisa", "lounge", "passos", "silencio"])
    p.add_argument("--duration", type=float, default=5)
    p.add_argument("--output", default="")
    a = p.parse_args()
    out = generate_ambient_audio(a.style, a.duration, a.output or None)
    print(f"Áudio gerado: {out}")
