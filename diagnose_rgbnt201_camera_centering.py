"""Measure RGBNT201 retrieval with and without test-time camera normalization.

The protocol deletes same-identity/same-camera gallery items but keeps every
same-camera *other-identity* item, so 55% of the remaining candidates share the
query's camera. If the embedding carries a per-camera offset, those candidates
outrank the genuine cross-camera positives. This script estimates that offset
from unlabelled evaluation features and removes it, without touching the model.

Modes are applied to the same extracted features, so only the normalization
differs:

    raw            the checkpoint's own features (sanity check: RGB_to_RGB must
                   reproduce the 16.87% Rank-1 of the supplied report)
    center         subtract each (modality, camera) feature mean, then L2 normalize
    center_remove  center, then project out the dominant principal directions
    whiten         zero-mean + PCA whitening over all evaluation features
    center_whiten  both, in that order

Full whitening is unstable here: the covariance is 768x768 but the evaluation
scope holds well under a thousand images, so the smallest eigenvalues are noise
and 1/sqrt(lambda) amplifies them. Expect ``whiten`` to collapse the ranking; it
is kept only as a documented negative control.

All statistics are computed from the query/gallery features themselves, which is
a transductive normalization: it uses unlabelled test images, never labels. It
must be reported as such, and the plain ``raw`` row stays the comparable number.

Usage::

    python diagnose_rgbnt201_camera_centering.py \
        --checkpoint logs/source9_full/checkpoint_last.pth --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from datasets.unified import load_collection
from train_baseline import make_image_transform
from utils.evaluation import _FeatureCache, build_catalog, load_evaluation_model
from utils.retrieval import evaluate_retrieval


DEFAULT_TASKS = ("rgbnt201/RGB_to_RGB", "rgbnt201/NIR_to_NIR", "rgbnt201/TIR_to_TIR",
                 "rgbnt201/RGB_to_NIR", "rgbnt201/TIR_to_RGB")
REFERENCE = {  # the supplied epoch-25 report, used as a plumbing check for "raw"
    "rgbnt201/RGB_to_RGB": 16.86602870813397,
    "rgbnt201/NIR_to_NIR": 11.602870813397129,
    "rgbnt201/TIR_to_TIR": 18.779904306220097,
}


def _rows(records, modality, camera):
    return [index for index, record in enumerate(records)
            if record.modality == modality and record.camera_id == camera]


def camera_centering(features, records, strength=1.0):
    """Remove each (modality, camera) mean feature direction.

    Grouping by modality as well as camera keeps a cross-modal task meaningful:
    for a same-modality task both records come from one modality, so this is
    exactly per-camera centering. ``strength`` above one over-corrects, which can
    help when the sample mean underestimates the true offset.
    """
    centered = features.clone()
    for modality, camera in sorted({(record.modality, record.camera_id) for record in records}, key=str):
        rows = _rows(records, modality, camera)
        if rows:
            mean = centered[rows].mean(dim=0, keepdim=True)
            centered[rows] = centered[rows] - strength * mean
    return F.normalize(centered, p=2, dim=1)


def remove_components(features, count):
    """Project out the ``count`` dominant principal directions.

    Removing one to three directions removes a global appearance direction
    without the numerical blow-up of full whitening at this sample size.
    """
    if count <= 0:
        return F.normalize(features, p=2, dim=1)
    centered = features - features.mean(dim=0, keepdim=True)
    covariance = centered.T @ centered / max(1, len(centered) - 1)
    _values, vectors = torch.linalg.eigh(covariance.double())
    top = vectors[:, -count:].float()
    return F.normalize(features - (features @ top) @ top.T, p=2, dim=1)


def whitening(features, epsilon=1e-5):
    """Zero-mean PCA whitening over the given feature matrix."""
    centered = features - features.mean(dim=0, keepdim=True)
    count = max(1, len(centered) - 1)
    covariance = centered.T @ centered / count
    values, vectors = torch.linalg.eigh(covariance.double())
    values = values.clamp_min(epsilon).rsqrt()
    transform = (vectors * values) @ vectors.T
    return F.normalize((centered.double() @ transform).float(), p=2, dim=1)


def normalize(mode, query_features, gallery_features, query, gallery, *, strength=1.0, components=0):
    """Apply one normalization mode; statistics come from query+gallery rows."""
    if mode == "raw":
        return F.normalize(query_features, p=2, dim=1), F.normalize(gallery_features, p=2, dim=1)
    combined = torch.cat((query_features, gallery_features), dim=0)
    records = list(query) + list(gallery)
    if mode == "center":
        combined = camera_centering(combined, records, strength)
    elif mode == "center_remove":
        combined = remove_components(camera_centering(combined, records, strength), components)
    elif mode == "whiten":
        combined = whitening(combined)
    elif mode == "center_whiten":
        combined = whitening(camera_centering(combined, records, strength))
    else:
        raise ValueError(f"Unknown normalization mode: {mode}")
    return combined[:len(query)], combined[len(query):]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifests", help="Defaults to the manifest directory saved in the checkpoint")
    parser.add_argument("--data-root", help="Defaults to the data root saved in the checkpoint")
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    parser.add_argument("--modes", nargs="+", default=["raw", "center"],
                        choices=["raw", "center", "center_remove", "whiten", "center_whiten"])
    parser.add_argument("--strength", type=float, default=1.0,
                        help="Camera-mean subtraction scale for center/center_remove")
    parser.add_argument("--remove-components", type=int, default=3,
                        help="Principal directions removed by the center_remove mode")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("logs/rgbnt201_camera_centering.json"))
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    torch.set_num_threads(4)
    model, config, mappings, info = load_evaluation_model(args.checkpoint, device)
    collection = load_collection(args.manifests or config["manifests"],
                                 data_root=args.data_root or config.get("data_root"))
    collection.bundles = [bundle for bundle in collection.bundles if bundle.name == "rgbnt201"]
    catalog = build_catalog(collection, mappings, task_names=args.tasks, include_cross_modal=True)
    cache = _FeatureCache(model, collection, mappings, device,
                          make_image_transform(config, train=False), args.batch_size, 0)

    results, checks = {}, []
    print(f"{'task':26} {'mode':14} {'R1':>7} {'R5':>7} {'R10':>7} {'mAP':>7} {'mINP':>7}")
    for entry in catalog:
        query, gallery = entry["query_records"], entry["gallery_records"]
        query_features, gallery_features = cache.get(query), cache.get(gallery)
        results[entry["task"]] = {}
        for mode in args.modes:
            q, g = normalize(mode, query_features, gallery_features, query, gallery,
                             strength=args.strength, components=args.remove_components)
            metrics = evaluate_retrieval(q, g, query, gallery, entry["protocol"], chunk_size=128)
            results[entry["task"]][mode] = {
                "Rank1": metrics["Rank1"], "Rank5": metrics["Rank5"], "Rank10": metrics["Rank10"],
                "mAP": metrics["mAP"], "mINP": metrics["mINP"],
                "valid_queries": metrics["valid_queries"],
            }
            print(f"{entry['task']:26} {mode:14} {100 * metrics['Rank1']:7.2f} {100 * metrics['Rank5']:7.2f} "
                  f"{100 * metrics['Rank10']:7.2f} {100 * metrics['mAP']:7.2f} {100 * metrics['mINP']:7.2f}")
        reference = REFERENCE.get(entry["task"])
        if reference is not None:
            checks.append({"task": entry["task"], "reference_rank1_percent": reference,
                           "raw_rank1_percent": 100 * results[entry["task"]]["raw"]["Rank1"],
                           "matches_reference": abs(100 * results[entry["task"]]["raw"]["Rank1"] - reference) < 0.02})

    print("\ncameras in the evaluation scope:",
          sorted({record.camera_id for entry in catalog
                  for record in entry["query_records"]}, key=str))
    for check in checks:
        print(f"plumbing check {check['task']}: raw {check['raw_rank1_percent']:.2f}% "
              f"vs report {check['reference_rank1_percent']:.2f}% -> {check['matches_reference']}")
    report = {"checkpoint": {"path": info["path"], "sha256": info["sha256"], "epoch": info["epoch"]},
              "transductive_normalization": True, "results": results, "checks": checks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output.resolve()}")
    return report


if __name__ == "__main__":
    main()
