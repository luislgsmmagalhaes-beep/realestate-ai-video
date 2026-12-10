# 🏠 Real Estate AI Video Generator

Transforme **fotografias estáticas de imóveis** em **vídeos verticais 9:16** (Stories/Reels/TikTok) com IA **100% open-source e local** — sem chaves de API pagas nem créditos externos.

## ✨ Funcionalidades

| # | Funcionalidade | Implementação |
|---|---|---|
| 1 | **Upload de imagem** | Gradio (salas, quartos, cozinhas, fachadas) com ajuste automático para 1080×1920 / 1920×1080 / 1080×1080 |
| 2 | **Image-to-Video** | Diffusers: **Wan2.1**, **CogVideoX**, **SVD** + fallback **Ken Burns** (CPU, instantâneo) |
| 3 | **Presets imobiliários** | 🎥 Drone Interior (push-in) · 🌿 Movimento Natural (cortinas/luz) · 💡 Luzes On/Off (dia/noite) |
| 4 | **Virtual Staging** | Inpainting opcional com máscara desenhada na UI (SD 1.5) |
| 5 | **Áudio ambiente** | AudioGen (se instalado) ou síntese local: brisa, lounge, passos — fusão com ffmpeg |
| 6 | **Exportação** | MP4 H.264 otimizado (`yuv420p` + `faststart`) pronto para redes sociais |

## 🚀 Instalação

### Opção A — Docker (recomendado, com GPU)

```bash
docker compose up --build
# Abra http://localhost:7860
```

### Opção B — Python local

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

> **GPU (CUDA):** instale o PyTorch com CUDA antes do `requirements.txt`:
> `pip install torch --index-url https://download.pytorch.org/whl/cu121`
> **Apple Silicon (MPS):** o PyTorch padrão já usa MPS automaticamente.

## 🖥️ Utilização

1. **Upload** — envie a foto do imóvel (opcional: ative *Virtual Staging* e desenhe a máscara da sala vazia).
2. **Movimento** — escolha modelo, preset, formato (vertical/horizontal), duração e FPS.
3. **Áudio** — escolha o ambiente (brisa/lounge/passos) e o volume.
4. **Resultado** — clique em **Gerar Vídeo** e descarregue o MP4.

## ⌨️ CLI (sem interface)

```bash
# Modo rápido (CPU, sem GPU):
python pipeline_video.py --input foto.jpg --output saida.mp4 --preset drone

# Com modelo IA (requer GPU + download do modelo):
python pipeline_video.py --input foto.jpg --model wan2.1 --preset natural --resolution vertical

# Só áudio:
python pipeline_audio.py --style lounge --duration 5
```

## 📁 Estrutura

```
.
├── app.py               # Interface Gradio (Upload | Movimento | Áudio | Resultado)
├── pipeline_video.py    # Inferência vídeo (Diffusers + Ken Burns) e virtual staging
├── pipeline_audio.py    # Áudio ambiente (AudioGen / síntese local) + fusão ffmpeg
├── config.py            # Modelos, presets, resoluções e deteção de dispositivo
├── utils.py             # Pré-processamento de imagem e codificação MP4
├── requirements.txt     # Dependências open-source
├── Dockerfile           # CUDA 12.1 + ffmpeg
├── docker-compose.yml   # GPU opcional, volume de outputs
└── outputs/             # Vídeos gerados (gitignored)
```

## ⚙️ Modelos

| Modelo | ID Hugging Face | Requisitos |
|---|---|---|
| Wan2.1 (1.3B) | `Wan-AI/Wan2.1-T2V-1.3B` | GPU 8GB+ VRAM |
| CogVideoX (2B) | `zai-org/CogVideoX-2b` | GPU 8GB+ VRAM |
| SVD XT | `stabilityai/stable-video-diffusion-img2vid-xt` | GPU 6GB+ VRAM |
| **Ken Burns** | — (local) | **CPU, instantâneo** ✅ |

Os pesos são descarregados automaticamente na primeira utilização e guardados em `.cache/huggingface/`.

## 🔧 Notas técnicas

- **Fallback inteligente:** sem GPU ou sem pesos, a app usa o motor Ken Burns (zoom/pan cinematográfico) — ideal para testar o fluxo completo.
- **Áudio:** se `audiocraft` estiver instalado, o AudioGen gera áudio por texto; caso contrário, sons são sintetizados com NumPy.
- **ffmpeg:** o binário vem com `imageio-ffmpeg` (não precisa de instalar no sistema).
