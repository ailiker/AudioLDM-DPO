"""Generate one clip with the base AudioLDM and one with DPO ver5.

Both clips use the same text, seed, duration, sampling steps, and guidance scale.
"""

import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audioldm import build_model, save_wave, text_to_audio

CONFIG_PATH = ROOT / "config" / "inference.yaml"


def load_settings():
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        settings = yaml.safe_load(handle)
    settings["base_checkpoint"] = ROOT / settings["base_checkpoint"]
    settings["dpo_checkpoint"] = ROOT / settings["dpo_checkpoint"]
    return settings


def require_checkpoints(settings):
    missing = [
        path
        for path in (settings["base_checkpoint"], settings["dpo_checkpoint"])
        if not path.is_file()
    ]
    if missing:
        names = ", ".join(path.name for path in missing)
        raise FileNotFoundError(
            "모델 파일을 checkpoints 폴더에 넣어 주세요: "
            f"{names}. 파일명은 audioldm-s-full-v2.ckpt, ver5_audioldm_dpo.ckpt 입니다."
        )


def _write_clip(checkpoint, text, seed, duration, guidance_scale, ddim_steps, destination, model_name):
    model = build_model(ckpt_path=str(checkpoint), model_name=model_name)
    waveform = text_to_audio(
        model,
        text,
        None,
        int(seed),
        duration=float(duration),
        guidance_scale=float(guidance_scale),
        ddim_steps=int(ddim_steps),
        n_candidate_gen_per_text=1,
        batchsize=1,
    )
    temporary = destination.parent / f".tmp_{destination.stem}"
    temporary.mkdir(parents=True, exist_ok=True)
    save_wave(waveform, str(temporary), name=destination.stem)
    written = list(temporary.glob("*.wav"))
    if len(written) != 1:
        raise RuntimeError(f"{temporary} produced {len(written)} wav files")
    written[0].replace(destination)
    temporary.rmdir()
    del model, waveform
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate_pair(text, seed, duration, ddim_steps, guidance_scale):
    prompt = str(text).strip()
    if not prompt:
        raise ValueError("텍스트를 입력하세요.")
    settings = load_settings()
    require_checkpoints(settings)
    output_dir = ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base_path = output_dir / f"base_{stamp}.wav"
    dpo_path = output_dir / f"ver5_{stamp}.wav"
    shared = (prompt, int(seed), float(duration), float(guidance_scale), int(ddim_steps))
    _write_clip(settings["base_checkpoint"], *shared, base_path, settings["model_name"])
    _write_clip(settings["dpo_checkpoint"], *shared, dpo_path, settings["model_name"])
    return str(base_path), str(dpo_path)
