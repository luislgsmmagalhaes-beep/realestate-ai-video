"""Real Estate AI Video Generator — Interface Gradio.

Separadores: Upload | Movimento | Áudio | Resultado
Execução:  python app.py   (abre http://localhost:7860)
"""
from __future__ import annotations

from pathlib import Path

import gradio as gr
from PIL import Image

from config import AUDIO_STYLES, MODELS, MOTION_PRESETS, GenerationConfig
from pipeline_audio import add_audio_to_video
from pipeline_video import generate_video

MODEL_CHOICES = {v["label"]: k for k, v in MODELS.items()}
PRESET_CHOICES = {v["label"]: k for k, v in MOTION_PRESETS.items()}
AUDIO_CHOICES = {v: k for k, v in AUDIO_STYLES.items()}


def run_generation(
    image,
    model_label,
    preset_label,
    resolution,
    duration,
    fps,
    prompt_override,
    steps,
    guidance,
    seed,
    use_staging,
    staging_mask,
    audio_label,
    audio_volume,
    progress=gr.Progress(track_tqdm=True),
):
    if image is None:
        return None, "⚠️ Faça upload de uma fotografia do imóvel primeiro (separador Upload)."

    cfg = GenerationConfig(
        model=MODEL_CHOICES.get(model_label, "kenburns"),
        preset=PRESET_CHOICES.get(preset_label, "drone"),
        resolution=resolution,
        duration=int(duration),
        fps=int(fps),
        prompt_override=prompt_override or "",
        steps=int(steps),
        guidance=float(guidance),
        seed=int(seed),
        use_staging=bool(use_staging),
        audio_style=AUDIO_CHOICES.get(audio_label, "brisa"),
        audio_volume=float(audio_volume),
    )

    mask_img = None
    if use_staging and staging_mask is not None:
        mask_img = Image.fromarray(staging_mask).convert("L")

    try:
        progress(0.05, desc="A preparar imagem...")
        video_path = generate_video(Image.fromarray(image), cfg, staging_mask=mask_img, progress=progress)

        if cfg.audio_style != "silencio":
            progress(0.9, desc="A adicionar áudio ambiente...")
            video_path = add_audio_to_video(video_path, cfg.audio_style, cfg.duration, cfg.audio_volume)

        size_mb = Path(video_path).stat().st_size / (1024 * 1024)
        info = (
            f"✅ Vídeo pronto: **{Path(video_path).name}**\n"
            f"- Formato: {cfg.width}×{cfg.height} ({resolution})\n"
            f"- Duração: {cfg.duration}s @ {cfg.fps}fps\n"
            f"- Modelo: {MODELS[cfg.model]['label']}\n"
            f"- Movimento: {MOTION_PRESETS[cfg.preset]['label']}\n"
            f"- Áudio: {AUDIO_STYLES[cfg.audio_style]}\n"
            f"- Tamanho: {size_mb:.1f} MB\n"
            f"- Guardado em: `{video_path}`"
        )
        return str(video_path), info
    except Exception as exc:
        return None, f"❌ Erro: {exc}\n\nDica: use o modelo **Ken Burns (CPU)** para testar sem GPU."


with gr.Blocks(title="Real Estate AI Video Generator") as demo:
    gr.Markdown(
        "# 🏠 Real Estate AI Video Generator\n"
        "Transforme fotografias de imóveis em **vídeos verticais 9:16** para Stories/Reels/TikTok "
        "com IA open-source local — sem chaves de API pagas.\n\n"
        "**Fluxo:** 1) Upload da foto → 2) Escolha o movimento → 3) Adicione áudio → 4) Gere e descarregue o MP4."
    )

    with gr.Tabs():
        # ---------------- Upload ----------------
        with gr.Tab("📤 Upload"):
            with gr.Row():
                with gr.Column(scale=1):
                    photo = gr.Image(label="Fotografia do imóvel (sala, quarto, cozinha, fachada)", type="numpy")
                    gr.Markdown(
                        "💡 Dicas: use fotos bem iluminadas (≥1080px). "
                        "A imagem é automaticamente ajustada para 1080×1920 (vertical) ou 1920×1080 (horizontal)."
                    )
                with gr.Column(scale=1):
                    use_staging = gr.Checkbox(
                        label="Virtual Staging (inpainting opcional)",
                        value=False,
                        info="Ative para inserir mobiliário numa sala vazia antes da animação.",
                    )
                    staging_mask = gr.Image(
                        label="Máscara da área vazia (desenhe sobre a foto)",
                        type="numpy",
                        sources=["upload"],
                        interactive=True,
                    )
                    gr.Markdown("Se ativar o Virtual Staging, desenhe a máscara sobre a zona onde quer mobiliário.")

        # ---------------- Movimento ----------------
        with gr.Tab("🎬 Movimento"):
            with gr.Row():
                with gr.Column(scale=1):
                    model_dd = gr.Dropdown(
                        label="Modelo de vídeo (open-source)",
                        choices=list(MODEL_CHOICES.keys()),
                        value=MODELS["kenburns"]["label"],
                        info="Ken Burns = instantâneo sem GPU. Wan2.1/CogVideoX/SVD = IA generativa (requer GPU).",
                    )
                    preset_dd = gr.Dropdown(
                        label="Preset de movimento imobiliário",
                        choices=list(PRESET_CHOICES.keys()),
                        value=MOTION_PRESETS["drone"]["label"],
                    )
                    prompt_box = gr.Textbox(
                        label="Prompt personalizado (opcional, modelos IA)",
                        placeholder="Ex.: slow push-in through a modern living room...",
                        lines=2,
                    )
                with gr.Column(scale=1):
                    resolution_dd = gr.Dropdown(
                        label="Formato de saída",
                        choices=["vertical", "horizontal", "square"],
                        value="vertical",
                        info="vertical = 1080×1920 (9:16) · horizontal = 1920×1080 (16:9) · square = 1080×1080",
                    )
                    duration_sl = gr.Slider(3, 10, value=5, step=1, label="Duração (segundos)")
                    fps_sl = gr.Slider(12, 30, value=24, step=1, label="FPS")
                    steps_sl = gr.Slider(10, 50, value=30, step=1, label="Steps de difusão (modelos IA)")
                    guidance_sl = gr.Slider(1.0, 15.0, value=7.5, step=0.5, label="Guidance scale (modelos IA)")
                    seed_box = gr.Number(label="Seed (reprodutibilidade)", value=42, precision=0)

        # ---------------- Áudio ----------------
        with gr.Tab("🔊 Áudio"):
            audio_dd = gr.Dropdown(
                label="Áudio ambiente (gerado localmente)",
                choices=list(AUDIO_CHOICES.keys()),
                value=AUDIO_STYLES["brisa"],
            )
            volume_sl = gr.Slider(0.0, 1.0, value=0.7, step=0.05, label="Volume")
            gr.Markdown(
                "Os sons são sintetizados localmente (brisa, lounge, passos) — "
                "sem bibliotecas externas. Se instalar `audiocraft`, o AudioGen é usado automaticamente."
            )

        # ---------------- Resultado ----------------
        with gr.Tab("✅ Resultado"):
            generate_btn = gr.Button("🎥 Gerar Vídeo", variant="primary", size="lg")
            with gr.Row():
                video_out = gr.Video(label="Vídeo final (MP4)")
                status_out = gr.Markdown(label="Estado")

    generate_btn.click(
        fn=run_generation,
        inputs=[
            photo, model_dd, preset_dd, resolution_dd, duration_sl, fps_sl,
            prompt_box, steps_sl, guidance_sl, seed_box,
            use_staging, staging_mask, audio_dd, volume_sl,
        ],
        outputs=[video_out, status_out],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, theme=gr.themes.Soft())
