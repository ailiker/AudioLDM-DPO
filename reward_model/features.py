"""CLAP pair features plus cached Audiobox CE, CU, PC, PQ scores."""

import json
from pathlib import Path

import torch

AXES = ("CE", "CU", "PC", "PQ")
PRIOR_SCORE_FILES = (
    "audiobox_evaluation/results/hf_examples234_scores.jsonl",
    "audiobox_evaluation/results/hf_examples5_scores.jsonl",
)


def clap_features(text_emb, audio_emb):
    return torch.cat(
        [text_emb, audio_emb, (text_emb - audio_emb).abs(), text_emb * audio_emb],
        dim=-1,
    )


def fit_audiobox_stats(audio_ids, scores):
    """Population mean and std from the given audio ids only."""
    matrix = torch.stack([scores[audio_id] for audio_id in sorted(audio_ids)])
    mean = matrix.mean(dim=0)
    std = matrix.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    return mean, std


def normalize_audiobox(raw_scores, mean, std):
    return (raw_scores - mean) / std


def pair_feature(text_emb, audio_emb, raw_score, mean, std):
    clap = clap_features(text_emb, audio_emb)
    extra = normalize_audiobox(raw_score, mean, std)
    return torch.cat([clap, extra], dim=-1)


def audio_ids_in(rows):
    ids = set()
    for row in rows:
        ids.add(row["chosen_audio_id"])
        ids.add(row["rejected_audio_id"])
    return ids


def stack_pairs(rows, text_cache, audio_cache, scores, mean, std):
    chosen = []
    rejected = []
    human_index = []
    for index, row in enumerate(rows):
        text = text_cache[row["prompt"]]
        chosen.append(
            pair_feature(text, audio_cache[row["chosen_audio"]], scores[row["chosen_audio_id"]], mean, std)
        )
        rejected.append(
            pair_feature(text, audio_cache[row["rejected_audio"]], scores[row["rejected_audio_id"]], mean, std)
        )
        if row["label_source"] == "human":
            human_index.append(index)
    return torch.stack(chosen), torch.stack(rejected), human_index


def _read_prior_scores(project_root):
    by_path = {}
    for relative in PRIOR_SCORE_FILES:
        path = Path(project_root) / relative
        if not path.is_file():
            raise FileNotFoundError(f"Audiobox score file is missing: {path}")
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            resolved = str(Path(item["path"]).resolve())
            if resolved in by_path:
                raise ValueError(f"Duplicate Audiobox score for {resolved}")
            values = []
            for axis in AXES:
                value = float(item[axis])
                if value != value or value in (float("inf"), float("-inf")):
                    raise ValueError(f"Non-finite {axis} in {path}:{line_number}")
                values.append(value)
            by_path[resolved] = torch.tensor(values, dtype=torch.float32)
    return by_path


def cache_audiobox_scores(rows, resolved, project_root, cache_path):
    """Reuse raw Audiobox outputs already produced for these WAV files."""
    cache_path = Path(cache_path)
    jsonl_path = cache_path.with_suffix(".jsonl")
    if cache_path.is_file() and jsonl_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if set(payload["scores"]) == {row["chosen_audio_id"] for row in rows} | {row["rejected_audio_id"] for row in rows}:
            print(f"loaded audiobox cache {cache_path} audios={len(payload['scores'])}")
            return payload["scores"]

    prior = _read_prior_scores(project_root)
    catalog = {}
    for row in rows:
        for side in ("chosen", "rejected"):
            audio_id = row[f"{side}_audio_id"]
            relative = row[f"{side}_audio"]
            path = Path(resolved[relative]).resolve()
            catalog[audio_id] = {
                "dataset_id": row["dataset_id"],
                "audio_id": audio_id,
                "relative_audio": relative,
                "audio_path": str(path),
            }
    if len(catalog) != 1160:
        raise RuntimeError(f"Expected 1160 unique audios, catalog has {len(catalog)}")

    scores = {}
    missing = []
    records = []
    for audio_id, info in catalog.items():
        raw = prior.get(info["audio_path"])
        if raw is None:
            missing.append(info)
            continue
        dataset_name = Path(info["audio_path"]).parents[2].name
        if dataset_name != info["dataset_id"]:
            raise RuntimeError(f"{audio_id} path dataset {dataset_name} != {info['dataset_id']}")
        if not info["audio_id"].startswith(info["dataset_id"] + ":"):
            raise RuntimeError(f"{audio_id} is not scoped by its dataset")
        scores[audio_id] = raw
        records.append({**info, **{axis: float(raw[index]) for index, axis in enumerate(AXES)}})
    if missing:
        preview = ", ".join(item["audio_id"] for item in missing[:5])
        raise RuntimeError(f"{len(missing)} WAV files have no Audiobox score, including {preview}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"axes": AXES, "scores": scores, "records": records}, cache_path)
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"audiobox cache audios={len(scores)} jsonl={jsonl_path}")
    return scores
