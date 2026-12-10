"""Configuração central do Real Estate AI Video Generator."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
CACHE_DIR = BASE_DIR / ".cache" / "huggingface"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Modelos open-source (Hugging Face)
MODELS = {
    "wan2.1": {
        "id": "Wan-AI/Wan2.1-T2V-1.3B",
        "label": "Wan2.1 (1.3B) — qualidade alta, GPU 8GB+",
        "pipeline": "wan",
        "default_frames": 49,
    },
    "cogvideox": {
        "id": "zai-org/CogVideoX-2b",
        "label": "CogVideoX (2B) — bom equilíbrio",
        "pipeline": "cogvideox",
        "default_frames": 49,
    },
    "svd": {
        "id": "stabilityai/stable-video-diffusion-img2vid-xt",
        "label": "Stable Video Diffusion XT — image-to-video",
        "pipeline": "svd",
        "default_frames": 25,
    },
    "kenburns": {
        "id": "kenburns",
        "label": "Ken Burns (sem IA / CPU) — instantâneo, sem GPU",
        "pipeline": "kenburns",
        "default_frames": 120,
    },
}

# Presets de movimento imobiliário
MOTION_PRESETS = {
    "drone": {
        "label": "Câmara Lenta / Drone Interior",
        "prompt": (
            "slow cinematic push-in dolly shot inside a bright modern real estate "
            "interior, smooth camera movement, architectural photography, photorealistic, "
            "natural daylight, high detail"
        ),
        "negative": "shaky, distorted, cartoon, low quality, flicker",
        "camera": {"zoom": 1.25, "pan_x": 0.0, "pan_y": -0.02, "motion_strength": 0.6},
    },
    "natural": {
        "label": "Movimento Natural",
        "prompt": (
            "gentle natural motion, curtains swaying softly in breeze, sunlight rays "
            "moving across the room, dust particles in light, living real estate video, "
            "photorealistic, cozy atmosphere"
        ),
        "negative": "static, frozen, distorted faces, cartoon",
        "camera": {"zoom": 1.05, "pan_x": 0.03, "pan_y": 0.0, "motion_strength": 0.35},
    },
    "lights": {
        "label": "Luzes On/Off (Dia/Noite)",
        "prompt": (
            "smooth day to night lighting transition, warm interior lights turning on, "
            "cozy evening ambiance, real estate showcase, photorealistic, cinematic"
        ),
        "negative": "flicker, sudden cut, overexposed, dark",
        "camera": {"zoom": 1.10, "pan_x": 0.0, "pan_y": 0.0, "motion_strength": 0.4},
    },
}

# Áudio ambiente (sintetizado localmente ou AudioGen)
AUDIO_STYLES = {
    "brisa": "Brisa suave + ambiente natural",
    "lounge": "Lounge relaxante (piano / pad)",
    "passos": "Passos + ambiente interior",
    "silencio": "Sem áudio",
}

RESOLUTIONS = {
    "vertical": (1080, 1920),   # 9:16 Stories/Reels/TikTok
    "horizontal": (1920, 1080), # 16:9 YouTube
    "square": (1080, 1080),     # 1:1 Feed
}

DEFAULTS = {
    "model": "kenburns",
    "preset": "drone",
    "resolution": "vertical",
    "duration": 5,      # segundos
    "fps": 24,
    "audio_style": "brisa",
    "audio_volume": 0.7,
    "steps": 30,        # steps de difusão (modelos IA)
    "guidance": 7.5,
    "seed": 42,
}


@dataclass
class GenerationConfig:
    model: str = DEFAULTS["model"]
    preset: str = DEFAULTS["preset"]
    resolution: str = DEFAULTS["resolution"]
    duration: int = DEFAULTS["duration"]
    fps: int = DEFAULTS["fps"]
    audio_style: str = DEFAULTS["audio_style"]
    audio_volume: float = DEFAULTS["audio_volume"]
    steps: int = DEFAULTS["steps"]
    guidance: float = DEFAULTS["guidance"]
    seed: int = DEFAULTS["seed"]
    prompt_override: str = ""
    use_staging: bool = False

    @property
    def size(self) -> tuple[int, int]:
        return RESOLUTIONS.get(self.resolution, RESOLUTIONS["vertical"])

    @property
    def width(self) -> int:
        return self.size[0]

    @property
    def height(self) -> int:
        return self.size[1]

    @property
    def num_frames(self) -> int:
        return max(8, int(self.duration * self.fps))


def get_device() -> str:
    """Deteta CUDA / MPS (Apple Silicon) / CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"
