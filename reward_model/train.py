"""Train the CLAP + Audiobox reward head on the original 2,694 pairs plus hf_examples6.

Examples 2-5 keep the fold assignment already used by reward_model_clap_audiobox.
Examples 6 is appended with the same Random(42) group split, continued after examples 5.
The previous checkpoint is not overwritten.
"""

import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch

from reward_model_clap_audiobox.dataset import assign_folds, read_rows, validate_rows
from reward_model_clap_audiobox.features import AXES
from reward_model_clap_audiobox.train import (
    clap_mlp_metrics,
    inference_check,
    run_final,
    run_new_model,
    smoke_test,
    write_comparison,
)
from reward_model_examples6.train import build_rows as build_examples6_rows
from reward_model_v2.cross_validation import run_cross_validation
from reward_model_v2.preprocess import cache_embeddings, load_config, load_frozen_clap, project_path

DATASETS = ("hf_examples2", "hf_examples3", "hf_examples4", "hf_examples5", "hf_examples6")
EXPECTED_COUNTS = {
    "hf_examples2": 600,
    "hf_examples3": 588,
    "hf_examples4": 540,
    "hf_examples5": 966,
    "hf_examples6": 720,
}
EXPECTED_VAL_PAIRS = (690, 684, 684, 684, 672)
EXPECTED_HUMAN = (192, 192, 192, 192, 186)


def _sort_key(prompt_uid, grouped, old_prompt):
    if prompt_uid in old_prompt:
        return old_prompt[prompt_uid]
    return min(grouped[prompt_uid]["prompts"])


def assign_combined(rows, project_root, seed=42):
    """Replay examples 2-5, then assign examples 6 with the same generator."""
    from reward_model_clap_audiobox.dataset import _old_prompt_order

    grouped = defaultdict(lambda: {"prompts": set(), "dataset": None})
    for row in rows:
        group = grouped[row["prompt_uid"]]
        group["prompts"].add(row["prompt"])
        group["dataset"] = row["dataset_id"]
    old_prompt = _old_prompt_order(project_root)
    generator = random.Random(int(seed))
    assigned = {}
    for dataset in DATASETS:
        prompt_uids = [uid for uid, group in grouped.items() if group["dataset"] == dataset]
        prompt_uids.sort(key=lambda uid: _sort_key(uid, grouped, old_prompt))
        generator.shuffle(prompt_uids)
        for index, prompt_uid in enumerate(prompt_uids):
            assigned[prompt_uid] = (index % 5) + 1
    if set(assigned) != set(grouped):
        raise RuntimeError("Fold assignment missed a prompt group")
    return assigned


def load_previous_folds(path):
    folds = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            folds[item["prompt_uid"]] = int(item["validation_fold"])
    return folds


def load_scores(previous_cache, examples6_scores, resolved):
    payload = torch.load(previous_cache, map_location="cpu", weights_only=False)
    scores = dict(payload["scores"])
    by_path = {}
    for line in Path(examples6_scores).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        by_path[str(Path(item["path"]).resolve())] = torch.tensor(
            [float(item[axis]) for axis in AXES],
            dtype=torch.float32,
        )
    for relative, path in resolved.items():
        if not str(relative).startswith("hf_examples6/"):
            continue
        audio_id = f"hf_examples6:{Path(relative).stem}"
        raw = by_path.get(str(Path(path).resolve()))
        if raw is None:
            raise RuntimeError(f"No Audiobox score for {relative}")
        scores[audio_id] = raw
    return scores


def build_dataset(config, project_root):
    original = read_rows(config["csv_path"])
    original_assigned = assign_folds(original, project_root, int(config["seed"]))
    _, resolved = validate_rows(original, config["audio_root"], original_assigned)
    examples6, resolved6 = build_examples6_rows(
        config["examples6_prompt_path"],
        config["examples6_rank_path"],
        config["audio_root"],
    )
    rows = original + examples6
    assigned = assign_combined(rows, project_root, int(config["seed"]))
    previous = load_previous_folds(config["previous_fold_path"])
    if len(previous) != 290:
        raise RuntimeError(f"Expected 290 saved prompt folds, found {len(previous)}")
    for prompt_uid, fold in previous.items():
        if assigned[prompt_uid] != fold or original_assigned[prompt_uid] != fold:
            raise RuntimeError(f"Fold changed for existing prompt {prompt_uid}")
    examples6_uids = {row["prompt_uid"] for row in examples6}
    if len(examples6_uids) != 120 or set(previous).intersection(examples6_uids):
        raise RuntimeError("Examples 6 prompt groups are not a new set of 120")

    counts = defaultdict(int)
    for row in rows:
        if float(row["weight"]) != 1.0:
            raise ValueError(f"{row['pair_id']} weight is not 1.0")
        if int(row["chosen_rank"]) >= int(row["rejected_rank"]):
            raise ValueError(f"{row['pair_id']} rank order is reversed")
        row["validation_fold"] = int(assigned[row["prompt_uid"]])
        counts[row["dataset_id"]] += 1
    if dict(counts) != EXPECTED_COUNTS:
        raise RuntimeError(f"Unexpected pair counts: {dict(counts)}")
    if len({row["pair_id"] for row in rows}) != 3414:
        raise RuntimeError("pair_id values are not unique")

    resolved = {**resolved, **resolved6}
    folds = {}
    for fold in range(1, 6):
        train_rows = [row for row in rows if row["validation_fold"] != fold]
        val_rows = [row for row in rows if row["validation_fold"] == fold]
        train_prompts = {row["prompt_uid"] for row in train_rows}
        val_prompts = {row["prompt_uid"] for row in val_rows}
        train_audio = {row["chosen_audio_id"] for row in train_rows} | {row["rejected_audio_id"] for row in train_rows}
        val_audio = {row["chosen_audio_id"] for row in val_rows} | {row["rejected_audio_id"] for row in val_rows}
        if not train_prompts.isdisjoint(val_prompts) or not train_audio.isdisjoint(val_audio):
            raise RuntimeError(f"Fold {fold} leaks a prompt or audio")
        if len(val_rows) != EXPECTED_VAL_PAIRS[fold - 1]:
            raise RuntimeError(f"Fold {fold} has {len(val_rows)} validation pairs")
        human_count = sum(row["label_source"] == "human" for row in val_rows)
        if human_count != EXPECTED_HUMAN[fold - 1]:
            raise RuntimeError(f"Fold {fold} human pairs {human_count}")
        folds[fold] = {"train": train_rows, "validation": val_rows}
    return rows, resolved, folds


def save_split(rows, output_dir):
    directory = Path(output_dir) / "split"
    directory.mkdir(parents=True, exist_ok=True)
    seen = {}
    for row in rows:
        seen[row["prompt_uid"]] = {
            "prompt_uid": row["prompt_uid"],
            "dataset_id": row["dataset_id"],
            "prompt": row["prompt"],
            "validation_fold": int(row["validation_fold"]),
        }
    path = directory / "fold_assignments.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for item in seen.values():
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    config = load_config(Path(__file__).resolve().parent / "config.yaml")
    for key in (
        "csv_path",
        "examples6_prompt_path",
        "examples6_rank_path",
        "examples6_score_path",
        "previous_score_cache",
        "previous_fold_path",
        "audio_root",
        "output_dir",
        "cache_dir",
        "audiobox_checkpoint",
    ):
        config[key] = project_path(ROOT, config[key])
    Path(config["output_dir"]).mkdir(parents=True, exist_ok=True)
    device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required")
    print(
        f"gpu={torch.cuda.get_device_name(device)} "
        f"free_mb={torch.cuda.mem_get_info(device)[0] / 1024 ** 2:.0f} "
        f"visible={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        flush=True,
    )
    started = time.perf_counter()
    rows, resolved, folds = build_dataset(config, ROOT)
    save_split(rows, config["output_dir"])
    scores = load_scores(config["previous_score_cache"], config["examples6_score_path"], resolved)
    needed = {row["chosen_audio_id"] for row in rows} | {row["rejected_audio_id"] for row in rows}
    if set(scores) != needed or len(scores) != 1640:
        raise RuntimeError(f"Expected 1640 Audiobox scores, found {len(scores)}")
    print("data_ok pairs=3414 prompts=410 audios=1640 previous_folds_unchanged=290", flush=True)

    encoder, clap_info = load_frozen_clap(config["model_name"], device)
    clap_info["audio_root"] = str(config["audio_root"])
    audio_cache, text_cache, embed_dim = cache_embeddings(
        encoder,
        rows,
        clap_info,
        Path(config["cache_dir"]) / "embeddings.pt",
        device,
        int(config["embed_batch_size"]),
    )
    if embed_dim != 512:
        raise RuntimeError(f"Expected CLAP dim 512, found {embed_dim}")
    smoke_test(folds, text_cache, audio_cache, scores, config, device)

    torch.cuda.reset_peak_memory_stats(device)
    baseline_config = dict(config)
    baseline_config["output_dir"] = Path(config["output_dir"]) / "clap_mlp_baseline"
    _, baseline_results = run_cross_validation(
        folds,
        audio_cache,
        text_cache,
        embed_dim,
        baseline_config,
        device,
        clap_info,
    )
    clap_mlp = clap_mlp_metrics(folds, baseline_results, audio_cache, text_cache, embed_dim, config, device)
    selected, new_results = run_new_model(
        folds,
        text_cache,
        audio_cache,
        scores,
        config,
        device,
        clap_info,
        config["audiobox_checkpoint"],
    )
    final_path, final_metrics, _, _ = run_final(
        rows,
        text_cache,
        audio_cache,
        scores,
        config,
        device,
        clap_info,
        config["audiobox_checkpoint"],
        selected["e_final"],
    )
    named_path = Path(config["output_dir"]) / "reward_model_combined_3414.pt"
    final_path.replace(named_path)
    write_comparison(new_results, clap_mlp, Path(config["output_dir"]))
    inference = inference_check(named_path, rows, resolved, device, config["output_dir"])
    report = {
        "seconds": time.perf_counter() - started,
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / 1024 ** 2,
        "parameters": 542081,
        "pairs": 3414,
        "previous_pairs": 2694,
        "examples6_pairs": 720,
        "prompts": 410,
        "audios": 1640,
        "e_final": selected["e_final"],
        "best_epochs": selected["best_epochs"],
        "oof": selected["oof"],
        "final_train_loss": final_metrics["train_eval_loss"],
        "final_train_acc": final_metrics["train_pair_acc"],
        "checkpoint": str(named_path),
        "inference": inference,
        "note": (
            "Examples 2-5 keep their previous prompt folds. "
            "Examples 6 adds 720 Audiobox-ranked pairs. "
            "Human-label metrics use the original 954 human pairs only."
        ),
    }
    (Path(config["output_dir"]) / "run_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"done seconds={report['seconds']:.1f} peak_vram_mb={report['peak_vram_mb']:.1f} "
        f"e_final={selected['e_final']} checkpoint={named_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
