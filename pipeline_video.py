"""Pipeline de vídeo: fotografia -> vídeo animado (9:16 / 16:9).

Estratégia em duas camadas:
1. **Modelos IA open-source (Diffusers)** — Wan2.1, CogVideoX ou SVD.
   Carregados sob demanda; requerem GPU (CUDA/MPS) e RAM/VRAM suficiente.
2. **Fallback Ken Burns (CPU)** — efeito cinematográfico de zoom/pan
   gerado com Pillow/OpenCV. Permite executar e demonstrar a app
   imediatamente, sem GPU e sem descarregar pesos de vários GB.

Uso CLI:
    python pipeline_video.py --input foto.jpg --output saida.mp4 --preset drone
    python pipeline_video.py --input foto.jpg --model kenburns --resolution vertical
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image

from config import MODELS, MOTION_PRESETS, GenerationConfig, get_device
from utils import preprocess_image, save_frames_to_mp4


# ---------------------------------------------------------------------------
# Fallback Ken Burns (sempre disponível, sem GPU)
# ---------------------------------------------------------------------------

def _ken_burns_frames(
    image: Image.Image,
    num_frames: int,
    preset_key: str,
) -> list[Image.Image]:
    """Gera frames com zoom/pan suave conforme o preset.

    - drone:    push-in lento (zoom 1.0 -> 1.25)
    - natural:  pan lateral subtil + zoom mínimo
    - lights:   zoom mínimo + transição dia->noite (escurece progressivamente)
    """
    preset = MOTION_PRESETS.get(preset_key, MOTION_PRESETS["drone"])
    cam = preset["camera"]
    zoom_total = float(cam["zoom"])
    pan_x_total = float(cam["pan_x"])
    pan_y_total = float(cam["pan_y"])

    w, h = image.size
    frames: list[Image.Image] = []

    # Pré-aumenta para permitir pan sem bordas vazias
    big_w, big_h = int(w * 1.35), int(h * 1.35)
    big = image.resize((big_w, big_h), Image.LANCZOS)

    for i in range(num_frames):
        t = i / max(1, num_frames - 1)
        # easing suave (ease-in-out)
        e = 0.5 - 0.5 * math.cos(math.pi * t)

        crop_w = int(big_w / (1.0 + (zoom_total - 1.0) * e))
        crop_h = int(big_h / (1.0 + (zoom_total - 1.0) * e))
        cx = big_w / 2 + pan_x_total * big_w * (e - 0.5)
        cy = big_h / 2 + pan_y_total * big_h * (e - 0.5)
        left = max(0, min(big_w - crop_w, int(cx - crop_w / 2)))
        top = max(0, min(big_h - crop_h, int(cy - crop_h / 2)))

        frame = big.crop((left, top, left + crop_w, top + crop_h)).resize((w, h), Image.LANCZOS)

        if preset_key == "lights":
            # Transição dia -> noite: escurece e aquece os tons
            import numpy as np

            arr = np.asarray(frame).astype(np.float32)
            brightness = 1.0 - 0.45 * e
            arr *= brightness
            arr[..., 0] *= 1.05  # leve tom quente
            arr[..., 2] *= 0.92
            frame = Image.fromarray(arr.clip(0, 255).astype("uint8"))

        frames.append(frame)
    return frames


# ---------------------------------------------------------------------------
# Pipeline Diffusers (GPU) — Wan2.1 / CogVideoX / SVD
# ---------------------------------------------------------------------------

class DiffusersVideoPipeline:
    """Carrega e executa um pipeline image-to-video do Diffusers."""

    def __init__(self, model_key: str):
        self.model_key = model_key
        self.model_id = MODELS[model_key]["id"]
        self.device = get_device()
        self.pipe = None

    def load(self):
        if self.pipe is not None:
            return self.pipe
        import torch
        from diffusers import (
            CogVideoXPipeline,
            StableVideoDiffusionPipeline,
            WanPipeline,
        )

        dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32
        kind = MODELS[self.model_key]["pipeline"]

        if kind == "wan":
            self.pipe = WanPipeline.from_pretrained(self.model_id, torch_dtype=dtype)
        elif kind == "cogvideox":
            self.pipe = CogVideoXPipeline.from_pretrained(self.model_id, torch_dtype=dtype)
        elif kind == "svd":
            self.pipe = StableVideoDiffusionPipeline.from_pretrained(self.model_id, torch_dtype=dtype)
        else:
            raise ValueError(f"Modelo '{self.model_key}' não é um pipeline Diffusers.")

        self.pipe.to(self.device)
        # Economia de memória em GPUs pequenas
        try:
            self.pipe.enable_model_cpu_offload()
        except Exception:
            pass
        return self.pipe

    def generate(self, image: Image.Image, cfg: GenerationConfig) -> list[Image.Image]:
        pipe = self.load()
        preset = MOTION_PRESETS.get(cfg.preset, MOTION_PRESETS["drone"])
        prompt = cfg.prompt_override.strip() or preset["prompt"]
        num_frames = min(cfg.num_frames, MODELS[self.model_key]["default_frames"] + 24)

        import torch

        generator = torch.Generator(device=self.device).manual_seed(cfg.seed)

        if MODELS[self.model_key]["pipeline"] == "svd":
            result = pipe(
                image,
                num_frames=num_frames,
                num_inference_steps=cfg.steps,
                generator=generator,
            )
        else:
            result = pipe(
                prompt=prompt,
                image=image,
                num_frames=num_frames,
                num_inference_steps=cfg.steps,
                guidance_scale=cfg.guidance,
                generator=generator,
            )
        video_frames = result.frames[0]  # list[PIL.Image]
        return [f.resize((cfg.width, cfg.height), Image.LANCZOS) for f in video_frames]


# ---------------------------------------------------------------------------
# Virtual Staging (inpainting opcional)
# ---------------------------------------------------------------------------

def apply_virtual_staging(
    image: Image.Image,
    mask: Image.Image | None,
    prompt: str = "modern furnished living room, sofa, coffee table, plants, interior design, photorealistic",
) -> Image.Image:
    """Insere mobiliário numa sala vazia usando inpainting open-source.

    Requer `diffusers` + modelo de inpainting (ex.: runwayml/stable-diffusion-v1-5).
    Se indisponível, devolve a imagem original (fluxo não bloqueante).
    """
    if mask is None:
        return image
    try:
        import torch
        from diffusers import StableDiffusionInpaintPipeline

        device = get_device()
        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5", torch_dtype=dtype
        ).to(device)
        result = pipe(
            prompt=prompt,
            image=image,
            mask_image=mask,
            num_inference_steps=30,
            guidance_scale=7.5,
        )
        return result.images[0]
    except Exception as exc:  # pragma: no cover - caminho opcional
        print(f"[staging] Inpainting indisponível ({exc}); a usar imagem original.")
        return image


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------

def generate_video(
    input_image: Image.Image,
    cfg: GenerationConfig,
    staging_mask: Image.Image | None = None,
    progress: callable | None = None,
) -> Path:
    """Gera o MP4 final e devolve o caminho do ficheiro."""
    from utils import unique_output_path

    base = preprocess_image(input_image, cfg.width, cfg.height)

    if cfg.use_staging and staging_mask is not None:
        if progress:
            progress(0.1, desc="Virtual staging (inpainting)...")
        base = apply_virtual_staging(base, staging_mask)

    model_kind = MODELS.get(cfg.model, MODELS["kenburns"])["pipeline"]

    if model_kind == "kenburns":
        if progress:
            progress(0.2, desc="A gerar movimento (Ken Burns)...")
        frames = _ken_burns_frames(base, cfg.num_frames, cfg.preset)
    else:
        if progress:
            progress(0.2, desc=f"A carregar {MODELS[cfg.model]['id']}...")
        pipe = DiffusersVideoPipeline(cfg.model)
        frames = pipe.generate(base, cfg)

    if progress:
        progress(0.85, desc="A codificar MP4...")
    out = unique_output_path(stem=f"imovel_{cfg.preset}")
    save_frames_to_mp4(frames, out, fps=cfg.fps)
    if progress:
        progress(1.0, desc="Concluído!")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Estate AI Video Generator (CLI)")
    parser.add_argument("--input", required=True, help="Fotografia do imóvel (JPG/PNG)")
    parser.add_argument("--output", default="", help="Caminho de saída MP4")
    parser.add_argument("--model", default="kenburns", choices=list(MODELS.keys()))
    parser.add_argument("--preset", default="drone", choices=list(MOTION_PRESETS.keys()))
    parser.add_argument("--resolution", default="vertical", choices=["vertical", "horizontal", "square"])
    parser.add_argument("--duration", type=int, default=5)
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()

    cfg = GenerationConfig(
        model=args.model, preset=args.preset,
        resolution=args.resolution, duration=args.duration, fps=args.fps,
    )
    image = Image.open(args.input)
    out = generate_video(image, cfg)
    if args.output:
        out.rename(args.output)
        out = Path(args.output)
    print(f"Vídeo gerado: {out} ({cfg.width}x{cfg.height}, {cfg.duration}s)")


if __name__ == "__main__":
    main()
