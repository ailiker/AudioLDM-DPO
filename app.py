"""Text-to-audio demo for the base AudioLDM and DPO ver5."""

import sys
from pathlib import Path

import gradio as gr
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_audio import generate_pair

SETTINGS = yaml.safe_load((ROOT / "config" / "inference.yaml").open(encoding="utf-8"))


def create_audio(text, seed, duration, ddim_steps, guidance_scale):
    try:
        base_path, dpo_path = generate_pair(text, seed, duration, ddim_steps, guidance_scale)
    except (FileNotFoundError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return base_path, dpo_path, base_path, dpo_path


with gr.Blocks(title="AudioLDM") as demo:
    gr.Markdown("같은 설정으로 Base AudioLDM과 DPO ver5 오디오를 생성합니다.")
    text = gr.Textbox(label="Text Prompt", lines=2)
    seed = gr.Number(label="Seed", value=SETTINGS["seed"], precision=0)
    duration = gr.Slider(2.5, 10, value=SETTINGS["duration"], step=2.5, label="오디오 길이(초)")
    ddim_steps = gr.Slider(50, 200, value=SETTINGS["ddim_steps"], step=50, label="샘플링 스텝")
    guidance_scale = gr.Slider(1, 5, value=SETTINGS["guidance_scale"], step=0.5, label="Guidance Scale")
    generate = gr.Button("오디오 생성")
    with gr.Row():
        base_audio = gr.Audio(label="Base AudioLDM", type="filepath", format="wav", buttons=["download"])
        dpo_audio = gr.Audio(label="DPO ver5 AudioLDM", type="filepath", format="wav", buttons=["download"])
    with gr.Row():
        base_file = gr.File(label="Base WAV 다운로드")
        dpo_file = gr.File(label="DPO ver5 WAV 다운로드")
    generate.click(
        create_audio,
        inputs=[text, seed, duration, ddim_steps, guidance_scale],
        outputs=[base_audio, dpo_audio, base_file, dpo_file],
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
