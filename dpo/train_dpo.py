"""Diffusion-DPO v5: ver1 settings with 30 epochs and no reference penalty.

Starts from the pretrained AudioLDM checkpoint. Earlier DPO weights are not loaded.
ver1 has no learning-rate scheduler, so the learning rate stays 1e-5 for all 30 epochs.
"""

import argparse
import contextlib
import copy
import csv
import math
import os
import random
import shutil
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audioldm.latent_diffusion.attention import BasicTransformerBlock, CrossAttention
from audioldm.pipeline import build_model
from audioldm.utils import get_metadata

EXPERIMENT = ROOT / "dpo"
PAIR_CSV = ROOT / "data" / "dpo_preference_pairs.csv"
LATENT_CACHE = ROOT / "cache" / "vae_latents.pt"
CONDITION_CACHE = ROOT / "cache" / "text_conditions.pt"
CHECKPOINT_DIR = EXPERIMENT / "checkpoints"
FINAL_DIR = EXPERIMENT / "final_model"
LORA_DIR = EXPERIMENT / "lora_adapter"
LOG_DIR = EXPERIMENT / "logs"
MODEL_NAME = "audioldm-s-full-v2"
SEED = 42
EPOCHS = 30
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01
LORA_RANK = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
BETA_DPO = 1000.0
GRAD_CLIP = 1.0
EFFECTIVE_PAIRS = 16
MICRO_PAIRS = 2
ACCUM_STEPS = 2
WORLD_SIZE = 4
LAMBDA_REF = 0.0
V1_UPDATES_PER_EPOCH = 154
MILESTONE_EPOCHS = (10, 15, 20, 25, 30)


class LoRALinear(nn.Module):
    def __init__(self, linear, rank, alpha, dropout):
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"LoRA expects nn.Linear, found {type(linear)}")
        self.linear = linear
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(self.rank, linear.in_features))
        self.lora_B = nn.Parameter(torch.zeros(linear.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.linear.weight.requires_grad_(False)
        if self.linear.bias is not None:
            self.linear.bias.requires_grad_(False)

    def forward(self, x):
        base = self.linear(x)
        dropped = self.lora_dropout(x)
        update = dropped.matmul(self.lora_A.transpose(0, 1)).matmul(self.lora_B.transpose(0, 1))
        return base + update * self.scaling


class IndexDataset(Dataset):
    def __init__(self, count):
        self.count = int(count)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return index


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unwrap(module):
    return module.module if isinstance(module, DDP) else module


def read_pairs():
    rows = list(csv.DictReader(PAIR_CSV.open(encoding="utf-8")))
    if len(rows) != 2460:
        raise RuntimeError(f"Expected 2460 preference pairs, found {len(rows)}")
    prompts = set()
    audios = set()
    for row in rows:
        chosen = ROOT / row["chosen_audio_path"]
        rejected = ROOT / row["rejected_audio_path"]
        if not chosen.is_file() or not rejected.is_file():
            raise FileNotFoundError(f"Missing pair audio: {row['chosen_audio_path']}")
        prompts.add(row["prompt"])
        audios.add(row["chosen_audio_path"])
        audios.add(row["rejected_audio_path"])
    if len(prompts) != 410 or len(audios) != 1640:
        raise RuntimeError(f"prompts={len(prompts)} audios={len(audios)}")
    return rows


def load_caches(pairs):
    if not LATENT_CACHE.is_file() or not CONDITION_CACHE.is_file():
        raise FileNotFoundError("Existing latent or conditioning cache is missing")
    latent_payload = torch.load(LATENT_CACHE, map_location="cpu", weights_only=False)
    condition_payload = torch.load(CONDITION_CACHE, map_location="cpu", weights_only=False)
    latents = latent_payload["latents"]
    conditions = condition_payload["conditions"]
    needed_audio = {row["chosen_audio_path"] for row in pairs} | {row["rejected_audio_path"] for row in pairs}
    needed_prompts = {row["prompt"] for row in pairs}
    if set(latents) != needed_audio or len(latents) != 1640:
        raise RuntimeError(f"Latent cache does not match the 1640 training audios: {len(latents)}")
    if set(conditions) != needed_prompts or len(conditions) != 410:
        raise RuntimeError(f"Condition cache does not match the 410 prompts: {len(conditions)}")
    return latents, conditions


def inject_lora(module, rank, alpha, dropout):
    layers = [child for child in module.modules() if isinstance(child, CrossAttention)]
    if not layers:
        raise RuntimeError("No CrossAttention layers were found for LoRA")
    for child in layers:
        for attr in ("to_q", "to_k", "to_v"):
            linear = getattr(child, attr)
            setattr(child, attr, LoRALinear(linear, rank, alpha, dropout).to(linear.weight.device))
        linear = child.to_out[0]
        child.to_out[0] = LoRALinear(linear, rank, alpha, dropout).to(linear.weight.device)


def lora_parameters(module):
    return [parameter for name, parameter in module.named_parameters() if "lora_A" in name or "lora_B" in name]


def lora_state_dict(module):
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in unwrap(module).named_parameters()
        if "lora_A" in name or "lora_B" in name
    }


def load_lora_state_dict(module, state):
    named = dict(unwrap(module).named_parameters())
    missing = [key for key in state if key not in named]
    if missing:
        raise RuntimeError(f"LoRA key missing from model: {missing[:3]}")
    for key, value in state.items():
        named[key].data.copy_(value.to(named[key].device))


def freeze_non_lora(module):
    trainable = 0
    for name, parameter in module.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            parameter.requires_grad_(True)
            trainable += parameter.numel()
        else:
            parameter.requires_grad_(False)
    if trainable == 0:
        raise RuntimeError("No trainable LoRA parameters")
    return trainable


def merge_lora(module):
    for child in module.modules():
        if not isinstance(child, CrossAttention):
            continue
        for attr in ("to_q", "to_k", "to_v"):
            layer = getattr(child, attr)
            if isinstance(layer, LoRALinear):
                update = layer.lora_B.detach().matmul(layer.lora_A.detach()) * layer.scaling
                layer.linear.weight.data.add_(update.to(layer.linear.weight.dtype))
                setattr(child, attr, layer.linear)
        output = child.to_out[0]
        if isinstance(output, LoRALinear):
            update = output.lora_B.detach().matmul(output.lora_A.detach()) * output.scaling
            output.linear.weight.data.add_(update.to(output.linear.weight.dtype))
            child.to_out[0] = output.linear


def reference_signature(module):
    total = torch.zeros((), device="cpu")
    with torch.no_grad():
        for parameter in module.parameters():
            total += parameter.detach().float().sum().cpu()
    return float(total)


def grad_norm(parameters):
    total = torch.zeros((), device="cpu")
    for parameter in parameters:
        if parameter.grad is not None:
            total += parameter.grad.detach().float().pow(2).sum().cpu()
    return float(torch.sqrt(total))


def batch_tensors(rows, latents, conditions, device):
    chosen = torch.stack([latents[row["chosen_audio_path"]] for row in rows]).to(device)
    rejected = torch.stack([latents[row["rejected_audio_path"]] for row in rows]).to(device)
    condition = torch.stack([conditions[row["prompt"]] for row in rows]).to(device)
    return chosen, rejected, condition


def unet_forward(unet, noisy, timesteps, condition):
    prediction = unet(noisy, timesteps, c_film=[condition])
    if isinstance(prediction, tuple):
        prediction = prediction[0]
    return prediction


def compute_losses(policy, reference, chosen, rejected, condition, beta, unet=None):
    batch = chosen.shape[0]
    latents = torch.cat([chosen, rejected], dim=0)
    condition = torch.cat([condition, condition], dim=0)
    noise = torch.randn_like(chosen).repeat(2, 1, 1, 1)
    timesteps = torch.randint(0, policy.num_timesteps, (batch,), device=chosen.device).long().repeat(2)
    noisy = policy.q_sample(latents, timesteps, noise=noise)
    prediction = unet_forward(policy.model if unet is None else unet, noisy, timesteps, condition)
    if policy.parameterization != "eps":
        raise RuntimeError(f"Expected epsilon prediction, found {policy.parameterization}")
    with torch.no_grad():
        reference_prediction = reference(noisy, timesteps, c_film=[condition]).detach()
    policy_mse = (prediction.float() - noise.float()).pow(2).mean(dim=(1, 2, 3))
    policy_chosen, policy_rejected = policy_mse.chunk(2)
    reference_mse = (reference_prediction.float() - noise.float()).pow(2).mean(dim=(1, 2, 3))
    reference_chosen, reference_rejected = reference_mse.chunk(2)
    chosen_delta = policy_chosen - reference_chosen
    rejected_delta = policy_rejected - reference_rejected
    logits = -0.5 * beta * (chosen_delta - rejected_delta)
    dpo_loss = -F.logsigmoid(logits).mean()
    chosen_mse = policy_chosen.mean()
    rejected_mse = policy_rejected.mean()
    policy_winner, policy_loser = prediction.chunk(2)
    reference_winner, reference_loser = reference_prediction.chunk(2)
    ref_loss_chosen = F.mse_loss(policy_winner.float(), reference_winner.detach().float())
    ref_loss_rejected = F.mse_loss(policy_loser.float(), reference_loser.detach().float())
    ref_loss = 0.5 * (ref_loss_chosen + ref_loss_rejected)
    if not torch.isfinite(dpo_loss) or not torch.isfinite(ref_loss):
        raise RuntimeError("Non-finite DPO or reference loss")
    if not torch.isfinite(chosen_mse) or not torch.isfinite(rejected_mse):
        raise RuntimeError("Non-finite chosen or rejected MSE")
    return dpo_loss, ref_loss, (logits > 0).sum(), logits.numel(), chosen_mse, rejected_mse


def build_local_model(local_rank):
    device = torch.device(f"cuda:{local_rank}")
    original = Path(get_metadata()[MODEL_NAME]["path"])
    if not original.is_file():
        raise FileNotFoundError(f"Pretrained AudioLDM checkpoint is missing: {original}")
    before = (original.stat().st_mtime, original.stat().st_size)
    policy = build_model(ckpt_path=str(original), model_name=MODEL_NAME)
    if (original.stat().st_mtime, original.stat().st_size) != before:
        raise RuntimeError("The pretrained AudioLDM checkpoint was modified")
    policy.to(device)
    policy.device = device
    torch.cuda.empty_cache()
    policy.eval()
    policy.cond_stage_model.embed_mode = "text"
    policy.cond_stage_model.unconditional_prob = 0.0
    if policy.parameterization != "eps":
        raise RuntimeError(f"Expected epsilon prediction, found {policy.parameterization}")
    policy.model_ema.copy_to(policy.model)
    reference = __import__("copy").deepcopy(policy.model).eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    seed_everything(SEED)
    inject_lora(policy.model, LORA_RANK, LORA_ALPHA, LORA_DROPOUT)
    for module in policy.model.modules():
        if isinstance(module, BasicTransformerBlock):
            module.checkpoint = False
    trainable = freeze_non_lora(policy)
    policy.model.eval()
    return policy, reference, trainable, original, before


def prepare_models(local_rank):
    policy = reference = original = None
    trainable = 0
    before = None
    for rank in range(dist.get_world_size()):
        if dist.get_rank() == rank:
            policy, reference, trainable, original, before = build_local_model(local_rank)
        dist.barrier()
    return policy, reference, trainable, original, before


def smoke_test(policy, reference, pairs, latents, conditions, beta):
    seed_everything(SEED)
    chosen, rejected, condition = batch_tensors(pairs[:2], latents, conditions, policy.device)
    policy.model.zero_grad(set_to_none=True)
    signature = reference_signature(reference)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        dpo_loss, ref_loss, _, _, _, _ = compute_losses(policy, reference, chosen, rejected, condition, beta)
    dpo_loss.backward()
    norm = grad_norm(lora_parameters(policy.model))
    policy.model.zero_grad(set_to_none=True)
    changed = abs(reference_signature(reference) - signature)
    value = float(dpo_loss.detach().cpu())
    ref_value = float(ref_loss.detach().cpu())
    if dist.get_rank() == 0:
        print(
            f"smoke_dpo={value:.6f} smoke_ref={ref_value:.6e} grad_norm={norm:.6e} ref_delta={changed:.3e}",
            flush=True,
        )
    if not math.isfinite(value) or abs(value - math.log(2)) > 0.05:
        raise RuntimeError(f"Initial DPO loss {value:.6f} is not near log(2)")
    if not math.isfinite(norm) or norm <= 0:
        raise RuntimeError("LoRA gradients were not produced")
    if changed != 0:
        raise RuntimeError("Reference weights changed during the smoke test")
    del chosen, rejected, condition, dpo_loss, ref_loss


def v1_optimizer_groups(num_pairs, epoch):
    order = list(range(num_pairs))
    generator = random.Random(SEED)
    for _ in range(epoch):
        generator.shuffle(order)
    groups = []
    cursor = 0
    while cursor < len(order):
        groups.append(order[cursor : cursor + EFFECTIVE_PAIRS])
        cursor += EFFECTIVE_PAIRS
    return groups


def assert_matches_v1():
    v1 = yaml.safe_load((ROOT / "audioldmDPOver1" / "training_config.yaml").read_text(encoding="utf-8"))
    checks = {
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "beta_dpo": BETA_DPO,
        "effective_batch_size": EFFECTIVE_PAIRS,
        "optimizer": "AdamW",
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip": GRAD_CLIP,
        "mixed_precision": "bf16",
        "seed": SEED,
        "prediction_type": "eps",
        "beta_scaling": "-0.5 * beta_dpo",
        "same_timestep_and_noise": True,
    }
    mismatches = []
    for key, value in checks.items():
        found = v1.get(key)
        same = found == value or (isinstance(value, float) and found is not None and float(found) == float(value))
        if not same:
            mismatches.append(f"{key}: ver1={found} ver5={value}")
    if int(v1.get("epochs")) != 10 or EPOCHS != 30:
        mismatches.append(f"epochs must change only from 10 to 30, ver1={v1.get('epochs')} ver5={EPOCHS}")
    if float(v1.get("learning_rate")) != 1e-5 or LEARNING_RATE != 1e-5:
        mismatches.append(f"learning rate must stay 1e-5, ver1={v1.get('learning_rate')} ver5={LEARNING_RATE}")
    if v1.get("scheduler") not in (None, "None"):
        mismatches.append(f"ver1 scheduler is not empty: {v1.get('scheduler')}")
    if LAMBDA_REF != 0.0:
        mismatches.append("reference penalty must stay at 0")
    if v1.get("micro_batch_size") != 4 or v1.get("gradient_accumulation") != 4:
        mismatches.append("ver1 micro/accumulation is not the recorded 4/4 single-GPU setting")
    if MICRO_PAIRS * ACCUM_STEPS * WORLD_SIZE != EFFECTIVE_PAIRS:
        mismatches.append("ver5 effective batch is not 16")
    if len(v1_optimizer_groups(2460, 1)) != V1_UPDATES_PER_EPOCH:
        mismatches.append("optimizer update count differs from ver1")
    if mismatches:
        raise RuntimeError("ver5 settings differ from ver1 beyond the allowed changes: " + "; ".join(mismatches))
    print(
        "v1_vs_v5 differences: epochs 10 -> 30; "
        "DDP world=4 micro_per_gpu=2 accumulation=2 instead of single-GPU micro=4 accumulation=4; "
        "effective_batch=16 and updates_per_epoch=154 unchanged; total updates 1540 -> 4620; "
        "learning_rate stays 1e-5; ver1 has no learning-rate scheduler, so epochs 1-10 keep the constant 1e-5 schedule "
        "and epochs 11-30 extend it by staying at the same constant 1e-5 with no decay or warmup rescaling; "
        "reference penalty is not used; Diffusion-DPO loss, frozen reference, optimizer, seed, noise, and LoRA targets match ver1",
        flush=True,
    )


def train(policy, reference, pairs, latents, conditions, beta, lambda_ref, unet):
    if lambda_ref != 0.0:
        raise RuntimeError("ver5 does not apply a reference penalty")
    seed_everything(SEED)
    device = policy.device
    rank = dist.get_rank()
    reference_before = reference_signature(reference)
    parameters = lora_parameters(policy.model)
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    if rank == 0:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        log_handle = (LOG_DIR / "training_log.csv").open("w", encoding="utf-8", newline="")
        writer = csv.DictWriter(
            log_handle,
            fieldnames=[
                "epoch",
                "dpo_loss",
                "chosen_mse",
                "rejected_mse",
                "preference_accuracy",
                "grad_norm",
                "learning_rate",
                "training_time",
                "steps",
                "global_step",
            ],
        )
        writer.writeheader()
    else:
        log_handle = None
        writer = None
    if rank == 0:
        started_copy = time.perf_counter()
        save_milestone_rehearsal(policy)
        print(f"milestone_copy_ok seconds={time.perf_counter() - started_copy:.1f}", flush=True)
    dist.barrier()
    started = time.perf_counter()
    global_step = 0
    for epoch in range(1, EPOCHS + 1):
        groups = v1_optimizer_groups(len(pairs), epoch)
        if len(groups) != V1_UPDATES_PER_EPOCH:
            raise RuntimeError(f"Expected {V1_UPDATES_PER_EPOCH} optimizer updates, found {len(groups)}")
        epoch_started = time.perf_counter()
        totals = torch.zeros(6, device=device)
        steps = 0
        for group_ids in groups:
            if len(group_ids) % dist.get_world_size() != 0:
                raise RuntimeError(f"Group of {len(group_ids)} pairs does not split across {dist.get_world_size()} GPUs")
            local_n = len(group_ids) // dist.get_world_size()
            local_ids = group_ids[rank * local_n : (rank + 1) * local_n]
            local_rows = [pairs[index] for index in local_ids]
            micros = [local_rows[index : index + MICRO_PAIRS] for index in range(0, len(local_rows), MICRO_PAIRS)]
            optimizer.zero_grad(set_to_none=True)
            for micro_index, micro_rows in enumerate(micros):
                sync = micro_index == len(micros) - 1
                context = contextlib.nullcontext() if sync else unet.no_sync()
                with context:
                    chosen, rejected, condition = batch_tensors(micro_rows, latents, conditions, device)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        dpo_loss, _ref_loss, correct, count, chosen_mse, rejected_mse = compute_losses(
                            policy, reference, chosen, rejected, condition, beta, unet=unet
                        )
                    (dpo_loss * (len(micro_rows) / len(local_rows))).backward()
                totals[0] += float(dpo_loss.detach().cpu()) * len(micro_rows)
                totals[1] += float(chosen_mse.detach().cpu()) * len(micro_rows)
                totals[2] += float(rejected_mse.detach().cpu()) * len(micro_rows)
                totals[3] += float(correct.detach().cpu())
                totals[4] += float(count)
                del chosen, rejected, condition, dpo_loss, _ref_loss, correct, chosen_mse, rejected_mse
            norm = grad_norm(parameters)
            if not math.isfinite(norm):
                raise RuntimeError(f"Non-finite gradient at epoch {epoch}")
            torch.nn.utils.clip_grad_norm_(parameters, GRAD_CLIP)
            optimizer.step()
            totals[5] += norm
            steps += 1
            global_step += 1
        if steps != V1_UPDATES_PER_EPOCH:
            raise RuntimeError(f"Epoch {epoch} ran {steps} updates, ver1 ran {V1_UPDATES_PER_EPOCH}")
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        pair_count = float(totals[4])
        dpo_mean = float(totals[0] / pair_count)
        chosen_mean = float(totals[1] / pair_count)
        rejected_mean = float(totals[2] / pair_count)
        accuracy = float(totals[3] / pair_count)
        mean_grad = float(totals[5] / (steps * dist.get_world_size()))
        learning_rate = float(optimizer.param_groups[0]["lr"])
        seconds = time.perf_counter() - epoch_started
        if reference_signature(reference) != reference_before:
            raise RuntimeError(f"Reference weights changed during epoch {epoch}")
        if abs(learning_rate - LEARNING_RATE) > 1e-12:
            raise RuntimeError(f"Learning rate changed to {learning_rate}")
        if rank == 0:
            writer.writerow(
                {
                    "epoch": epoch,
                    "dpo_loss": f"{dpo_mean:.8f}",
                    "chosen_mse": f"{chosen_mean:.8f}",
                    "rejected_mse": f"{rejected_mean:.8f}",
                    "preference_accuracy": f"{accuracy:.8f}",
                    "grad_norm": f"{mean_grad:.8f}",
                    "learning_rate": f"{learning_rate:.8e}",
                    "training_time": f"{seconds:.3f}",
                    "steps": steps,
                    "global_step": global_step,
                }
            )
            log_handle.flush()
            payload = {
                "epoch": epoch,
                "global_step": global_step,
                "lora": lora_state_dict(policy.model),
                "optimizer": optimizer.state_dict(),
                "beta_dpo": beta,
                "lambda_ref": lambda_ref,
                "learning_rate": learning_rate,
                "seed": SEED,
            }
            torch.save(payload, CHECKPOINT_DIR / f"epoch_{epoch:02d}.pt")
            torch.save(payload, CHECKPOINT_DIR / "latest.pt")
            if epoch in MILESTONE_EPOCHS:
                save_milestone(policy, epoch)
            print(
                f"epoch={epoch} dpo_loss={dpo_mean:.6f} chosen_mse={chosen_mean:.6f} "
                f"rejected_mse={rejected_mean:.6f} grad={mean_grad:.6f} acc={accuracy:.4f} "
                f"lr={learning_rate:.8e} steps={steps} seconds={seconds:.1f}",
                flush=True,
            )
        dist.barrier()
    if rank == 0:
        log_handle.close()
    return time.perf_counter() - started


def sync_ema(policy):
    model = unwrap(policy.model)
    shadows = dict(policy.model_ema.named_buffers())
    parameters = dict(model.named_parameters())
    missing = [name for name in parameters if name not in policy.model_ema.m_name2s_name]
    if missing:
        raise RuntimeError(f"EMA is missing UNet parameters: {missing[:3]}")
    for name, shadow_name in policy.model_ema.m_name2s_name.items():
        shadows[shadow_name].copy_(parameters[name].detach())
        parameters[name].requires_grad_(True)


def adapter_payload(policy, epoch):
    trainable = sum(parameter.numel() for parameter in lora_parameters(policy.model))
    return {
        "lora": lora_state_dict(policy.model),
        "rank": LORA_RANK,
        "alpha": LORA_ALPHA,
        "dropout": LORA_DROPOUT,
        "lambda_ref": 0.0,
        "epoch": epoch,
        "targets": ["CrossAttention.to_q", "CrossAttention.to_k", "CrossAttention.to_v", "CrossAttention.to_out.0"],
        "model_name": MODEL_NAME,
        "trainable_parameters": trainable,
    }


def save_milestone_rehearsal(policy):
    snapshot = copy.deepcopy(policy).cpu()
    merge_lora(snapshot.model)
    if any(isinstance(module, LoRALinear) for module in snapshot.model.modules()):
        raise RuntimeError("Rehearsal merge left LoRA modules in the copy")
    if not any(isinstance(module, LoRALinear) for module in policy.model.modules()):
        raise RuntimeError("Rehearsal removed LoRA from the live model")
    sync_ema(snapshot)
    del snapshot
    torch.cuda.empty_cache()


def save_milestone(policy, epoch):
    if epoch not in MILESTONE_EPOCHS:
        raise RuntimeError(f"Epoch {epoch} is not a full-model milestone")
    if not any(isinstance(module, LoRALinear) for module in policy.model.modules()):
        raise RuntimeError("Live model has no LoRA modules")
    free = shutil.disk_usage(EXPERIMENT).free
    if free < 6 * 1024 ** 3:
        raise RuntimeError(f"Less than 6 GiB free before saving epoch {epoch}: {free}")
    adapter_path = LORA_DIR / f"epoch_{epoch:02d}" / "adapter.pt"
    adapter_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(adapter_payload(policy, epoch), adapter_path)
    snapshot = copy.deepcopy(policy).cpu()
    merge_lora(snapshot.model)
    if any(isinstance(module, LoRALinear) for module in snapshot.model.modules()):
        raise RuntimeError("LoRA modules remained after merging the milestone copy")
    if not any(isinstance(module, LoRALinear) for module in policy.model.modules()):
        raise RuntimeError("Saving the milestone removed LoRA from the live model")
    sync_ema(snapshot)
    full_path = CHECKPOINT_DIR / "full" / f"epoch_{epoch:02d}" / "audioldm_dpo.ckpt"
    full_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": snapshot.state_dict()}, full_path)
    size = full_path.stat().st_size
    del snapshot
    torch.cuda.empty_cache()
    print(f"saved full model epoch={epoch} path={full_path} bytes={size}", flush=True)
    return full_path


def save_final(policy, trainable, lambda_ref):
    adapter = adapter_payload(policy, EPOCHS)
    adapter["trainable_parameters"] = trainable
    adapter["lambda_ref"] = lambda_ref
    LORA_DIR.mkdir(parents=True, exist_ok=True)
    adapter_path = LORA_DIR / "adapter.pt"
    torch.save(adapter, adapter_path)
    merge_lora(policy.model)
    if any(isinstance(module, LoRALinear) for module in policy.model.modules()):
        raise RuntimeError("LoRA modules remained after merging")
    sync_ema(policy)
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    final_path = FINAL_DIR / "audioldm_dpo.ckpt"
    torch.save({"state_dict": policy.state_dict()}, final_path)
    return adapter_path, final_path


def verify_load(final_path, latents, conditions, pairs):
    torch.cuda.empty_cache()
    model = build_model(ckpt_path=str(final_path), model_name=MODEL_NAME)
    weight_name = next(iter(model.model_ema.m_name2s_name))
    parameter = dict(model.model.named_parameters())[weight_name]
    before = parameter.detach().clone()
    with model.ema_scope("load-check"):
        during = parameter.detach().clone()
    if not torch.equal(before, during):
        raise RuntimeError("EMA inference weights differ from the merged UNet weights")
    row = pairs[0]
    latent = latents[row["chosen_audio_path"]].unsqueeze(0).to(model.device)
    condition = conditions[row["prompt"]].unsqueeze(0).to(model.device)
    timesteps = torch.zeros(1, device=model.device, dtype=torch.long)
    with torch.inference_mode():
        prediction = model.apply_model(latent, timesteps, condition)
    if not torch.isfinite(prediction).all():
        raise RuntimeError("Loaded model produced a non-finite noise prediction")
    del model, prediction
    torch.cuda.empty_cache()


def write_config(trainable):
    config = {
        "algorithm": "Diffusion-DPO",
        "version": 5,
        "model_name": MODEL_NAME,
        "start_checkpoint": "pretrained audioldm-s-full-v2",
        "preference_pairs": 2460,
        "prompts": 410,
        "audios": 1640,
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "learning_rate": LEARNING_RATE,
        "optimizer": "AdamW",
        "scheduler": None,
        "learning_rate_schedule": "constant 1e-5",
        "schedule_extension": (
            "ver1 has no epoch-dependent learning-rate scheduler. "
            "Epochs 1-10 stay at 1e-5, the same constant schedule as ver1. "
            "Epochs 11-30 extend that schedule by keeping 1e-5 with no decay, warmup, or rescaling."
        ),
        "weight_decay": WEIGHT_DECAY,
        "epochs": EPOCHS,
        "effective_batch_size": EFFECTIVE_PAIRS,
        "micro_batch_size_per_gpu": MICRO_PAIRS,
        "gradient_accumulation": ACCUM_STEPS,
        "world_size": WORLD_SIZE,
        "optimizer_updates_per_epoch": V1_UPDATES_PER_EPOCH,
        "backend": "nccl",
        "beta_dpo": BETA_DPO,
        "lambda_ref": LAMBDA_REF,
        "reference_penalty": False,
        "gradient_clip": GRAD_CLIP,
        "mixed_precision": "bf16",
        "seed": SEED,
        "trainable_parameters": trainable,
        "prediction_type": "eps",
        "mse_reduction": "mean over non-batch dimensions",
        "beta_scaling": "-0.5 * beta_dpo",
        "same_timestep_and_noise": True,
        "lora_targets": ["CrossAttention.to_q", "CrossAttention.to_k", "CrossAttention.to_v", "CrossAttention.to_out.0"],
        "reference_regularization": "not applied",
        "chosen_mse": "mean policy epsilon MSE on chosen latents",
        "rejected_mse": "mean policy epsilon MSE on rejected latents",
        "full_model_epochs": list(MILESTONE_EPOCHS),
        "differences_from_ver1": (
            "epochs 30; 4-GPU DDP with micro 2 and accumulation 2; "
            "constant learning rate 1e-5 extended from 10 epochs to 30 because ver1 has no scheduler"
        ),
    }
    (EXPERIMENT / "training_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume:
        raise RuntimeError("This run starts from the pretrained AudioLDM checkpoint")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", timeout=timedelta(hours=6))
    if dist.get_world_size() != WORLD_SIZE:
        raise RuntimeError(f"Expected {WORLD_SIZE} processes, found {dist.get_world_size()}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 is required")
    rank = dist.get_rank()
    print(f"rank={rank} gpu={torch.cuda.get_device_name(local_rank)}", flush=True)
    if rank == 0:
        assert_matches_v1()
    dist.barrier()
    pairs = read_pairs()
    latents, conditions = load_caches(pairs)
    policy, reference, trainable, original, original_stat = prepare_models(local_rank)
    if rank == 0:
        if trainable != 1802240:
            raise RuntimeError(f"Expected ver1's 1802240 trainable parameters, found {trainable}")
        print(f"trainable_parameters={trainable} cache=reused pairs=2460 lambda_ref={LAMBDA_REF}", flush=True)
        write_config(trainable)
    smoke_test(policy, reference, pairs, latents, conditions, BETA_DPO)
    dist.barrier()
    unet = DDP(policy.model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    elapsed = train(policy, reference, pairs, latents, conditions, BETA_DPO, LAMBDA_REF, unet)
    adapter_path = final_path = None
    if rank == 0:
        adapter_path, final_path = save_final(policy, trainable, LAMBDA_REF)
    del policy, reference, unet
    torch.cuda.empty_cache()
    dist.barrier()
    if rank == 0:
        full_paths = [CHECKPOINT_DIR / "full" / f"epoch_{epoch:02d}" / "audioldm_dpo.ckpt" for epoch in MILESTONE_EPOCHS]
        missing = [path for path in full_paths if not path.is_file()]
        if missing:
            raise RuntimeError(f"Missing full milestone models: {missing}")
        for path in full_paths + [final_path]:
            print(f"verify_load {path}", flush=True)
            verify_load(path, latents, conditions, pairs)
            print(f"ema_ok {path}", flush=True)
        after = original.stat()
        if (after.st_mtime, after.st_size) != original_stat:
            raise RuntimeError("The pretrained AudioLDM checkpoint was modified")
        print(
            f"done seconds={elapsed:.1f} trainable={trainable} lambda_ref={LAMBDA_REF:.1f} "
            f"adapter={adapter_path} final={final_path}",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
