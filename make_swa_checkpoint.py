"""Average evaluation snapshots into one weight-averaged model (SWA).

Epoch sweeps show a noisy, non-monotone curve on RGBNT201, so picking one epoch
by hand leaves a "how was the checkpoint chosen" question. Averaging the weights
of several consecutive epochs removes that choice: the recipe becomes "train N
epochs, average epochs a..b", which is a single deterministic artifact.

Inputs are the lightweight snapshots written by ``--save-epoch-checkpoints``,
which already carry the model, config and label mappings. Output has the same
format, so ``load_evaluation_model`` and every evaluation script accept it.

Floating-point tensors are averaged in float32 and cast back; integer/bool
buffers (e.g. num_batches_tracked) are copied from the first checkpoint. All
sources must share one config and one parameter layout.

Usage::

    python make_swa_checkpoint.py \
        --checkpoints logs/pilot_cross_camera_k2/checkpoint_epoch_000{2,4,6}.pth \
        --output logs/final_models/rgbnt201_swa.pth
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


_REQUIRED = ("format_version", "model", "config", "mappings", "epoch", "global_step")


def load_snapshot(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing snapshot: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or state.get("format_version") != 1:
        raise ValueError(f"Unsupported snapshot format: {path}")
    missing = [key for key in _REQUIRED if key not in state]
    if missing:
        raise ValueError(f"Snapshot {path} is missing {missing}")
    if not isinstance(state["model"], dict) or not state["model"]:
        raise ValueError(f"Snapshot {path} has an empty model state_dict")
    return state


def average_states(states, weights):
    names = list(states[0]["model"])
    for index, state in enumerate(states[1:], 1):
        if list(state["model"]) != names:
            raise ValueError(f"Checkpoint {index} has a different parameter layout")
    total = sum(weights)
    if total <= 0:
        raise ValueError("Weights must sum to a positive value")
    averaged, cosine = {}, []
    for name in names:
        tensors = [state["model"][name] for state in states]
        reference = tensors[0]
        for tensor in tensors[1:]:
            if tuple(tensor.shape) != tuple(reference.shape):
                raise ValueError(f"{name}: shape mismatch {tuple(reference.shape)} vs {tuple(tensor.shape)}")
            if tensor.dtype != reference.dtype:
                raise ValueError(f"{name}: dtype mismatch {reference.dtype} vs {tensor.dtype}")
        if not reference.is_floating_point():
            averaged[name] = reference.clone()
            continue
        accumulator = torch.zeros(reference.shape, dtype=torch.float32)
        for weight, tensor in zip(weights, tensors):
            accumulator += tensor.to(torch.float32) * weight
        mean = (accumulator / total).to(reference.dtype)
        averaged[name] = mean
        flat_mean, flat_first = mean.double().flatten(), reference.double().flatten()
        denominator = flat_mean.norm() * flat_first.norm()
        if denominator > 0:
            cosine.append(float(flat_mean @ flat_first / denominator))
    return averaged, names, cosine


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--weights", nargs="+", type=float,
                        help="Optional per-checkpoint weights; default is a plain mean")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    weights = args.weights or [1.0] * len(args.checkpoints)
    if len(weights) != len(args.checkpoints):
        parser.error("--weights must match --checkpoints one to one")
    states = [load_snapshot(path) for path in args.checkpoints]
    config = states[0]["config"]
    for path, state in zip(args.checkpoints[1:], states[1:]):
        if state["config"] != config:
            raise ValueError(f"Snapshot {path} was trained with a different configuration")

    averaged, names, cosine = average_states(states, weights)
    payload = {
        "format_version": 1,
        "model": averaged,
        "config": config,
        "mappings": states[0]["mappings"],
        "epoch": max(int(state["epoch"]) for state in states),
        "global_step": max(int(state["global_step"]) for state in states),
        "extra": {
            "pretrained_loading": (states[0].get("extra") or {}).get("pretrained_loading", {}),
            "swa": True,
            "swa_sources": [str(Path(path).resolve()) for path in args.checkpoints],
            "swa_source_epochs": [int(state["epoch"]) for state in states],
            "swa_weights": list(weights),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)

    print(f"averaged {len(states)} snapshots over {len(names)} tensors "
          f"(epochs {payload['extra']['swa_source_epochs']}, weights {list(weights)})")
    print(f"mean cosine(parameter, first source) = {sum(cosine) / len(cosine) if cosine else float('nan'):.6f}")
    print(f"lowest 3: " + ", ".join(f"{value:.6f}" for value in sorted(cosine)[:3]))
    size = args.output.stat().st_size / (1024 ** 2)
    print(f"Saved {args.output.resolve()} ({size:.0f} MiB)")
    return payload


if __name__ == "__main__":
    main()
