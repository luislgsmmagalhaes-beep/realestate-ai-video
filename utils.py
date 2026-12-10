"""Utilitários de imagem/vídeo partilhados."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageEnhance


def preprocess_image(
    image: Image.Image,
    target_w: int,
    target_h: int,
    enhance: bool = True,
) -> Image.Image:
    """Redimensiona com crop centrado para o formato alvo (9:16 ou 16:9).

    Mantém o centro da fotografia (ideal para fachadas/salas) e aplica
    um leve realce de cor/contraste para vídeo.
    """
    img = image.convert("RGB")
    src_w, src_h = img.size
    target_ratio = target_w / target_h
    src_ratio = src_w / src_h

    if src_ratio > target_ratio:
        # Imagem mais larga: corta nas laterais
        new_h = src_h
        new_w = int(src_h * target_ratio)
        left = (src_w - new_w) // 2
        img = img.crop((left, 0, left + new_w, new_h))
    else:
        # Imagem mais alta: corta em cima/baixo (mantém centro)
        new_w = src_w
        new_h = int(src_w / target_ratio)
        top = (src_h - new_h) // 2
        img = img.crop((0, top, new_w, top + new_h))

    img = img.resize((target_w, target_h), Image.LANCZOS)

    if enhance:
        img = ImageEnhance.Color(img).enhance(1.08)
        img = ImageEnhance.Contrast(img).enhance(1.05)
        img = ImageEnhance.Sharpness(img).enhance(1.10)
    return img


def save_frames_to_mp4(frames: list[Image.Image], output_path: str | Path, fps: int = 24) -> Path:
    """Escreve frames PIL num MP4 H.264 (via imageio-ffmpeg, sem depender de ffmpeg do sistema)."""
    import imageio.v2 as imageio
    import numpy as np

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=None,
        ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    for frame in frames:
        writer.append_data(np.asarray(frame))
    writer.close()
    return output_path


def mux_audio(video_path: str | Path, audio_path: str | Path, output_path: str | Path) -> Path:
    """Junta áudio ao vídeo com ffmpeg (binário do imageio-ffmpeg)."""
    import subprocess

    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "128k",
        "-shortest",
        "-movflags", "+faststart",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg falhou ao juntar áudio: {result.stderr[-800:]}")
    return output_path


def unique_output_path(stem: str = "video", suffix: str = ".mp4") -> Path:
    import time

    from config import OUTPUT_DIR

    ts = time.strftime("%Y%m%d_%H%M%S")
    return OUTPUT_DIR / f"{stem}_{ts}{suffix}"
