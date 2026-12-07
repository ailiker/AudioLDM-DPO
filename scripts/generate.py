"""Command-line generation with the same settings for both models."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_audio import generate_pair, load_settings


def main():
    settings = load_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--seed", type=int, default=int(settings["seed"]))
    parser.add_argument("--duration", type=float, default=float(settings["duration"]))
    parser.add_argument("--ddim-steps", type=int, default=int(settings["ddim_steps"]))
    parser.add_argument("--guidance-scale", type=float, default=float(settings["guidance_scale"]))
    args = parser.parse_args()
    base_path, dpo_path = generate_pair(
        args.text,
        args.seed,
        args.duration,
        args.ddim_steps,
        args.guidance_scale,
    )
    print(base_path)
    print(dpo_path)


if __name__ == "__main__":
    main()
