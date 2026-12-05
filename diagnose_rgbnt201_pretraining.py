"""Compare original CLIP and fine-tuned features on the same RGBNT201 retrieval tasks."""

import argparse
import json
from pathlib import Path

import torch

from datasets.unified import load_collection
from model.global_baseline import GlobalReIDBaseline
from train_baseline import backbone_class, make_image_transform
from utils.evaluation import (
    _FeatureCache, _hash_json, _record_signature, build_catalog, load_evaluation_model,
)
from utils.retrieval import evaluate_retrieval


TASKS = ("RGB_to_RGB", "TIR_to_TIR", "NIR_to_TIR", "TIR_to_NIR", "RGB_to_TIR", "TIR_to_RGB")


def measure(model, collection, mappings, config, catalog, device):
    cache = _FeatureCache(model.to(device).eval(), collection, mappings, device,
                          make_image_transform(config, train=False), 32, 0)
    scores = {}
    for entry in catalog:
        query, gallery = entry["query_records"], entry["gallery_records"]
        metrics = evaluate_retrieval(cache.get(query), cache.get(gallery), query, gallery,
                                     entry["protocol"], chunk_size=128)
        scores[entry["task"]] = dict(rank1_pct=100 * metrics["Rank1"], mAP_pct=100 * metrics["mAP"],
                                     queries=metrics["num_query"], gallery=metrics["num_gallery"])
    model.to("cpu")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", default=[
        "logs/source9_rgbnt201_epoch10_check/checkpoint_last.pth",
        "logs/source9_rgbnt201_cross_camera_25/checkpoint_last.pth",
    ])
    parser.add_argument("--pretrained", help="Original CLIP weights, defaults to the checkpoint config")
    parser.add_argument("--manifests")
    parser.add_argument("--data-root")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("logs/rgbnt201_pretraining_comparison.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.backends.mkldnn.enabled = False
    reference = None
    reports = []
    for index, checkpoint in enumerate(args.checkpoints):
        model, config, mappings, info = load_evaluation_model(checkpoint, "cpu")
        settings = {"model": config["model"]["name"], "architecture": config["model"]["architecture"],
                    "input": config["input"]}
        if reference is None:
            reference = settings
            collection = load_collection(args.manifests or config["manifests"],
                                         data_root=args.data_root or config["data_root"])
            collection.bundles = [bundle for bundle in collection.bundles if bundle.name == "rgbnt201"]
            catalog = build_catalog(collection, mappings, task_names=[f"rgbnt201/{task}" for task in TASKS])
            scopes = {entry["task"]: _hash_json(dict(
                protocol=entry["protocol"], query=_record_signature(entry["query_records"]),
                gallery=_record_signature(entry["gallery_records"]))) for entry in catalog}
            original, loading = backbone_class(config).from_pretrained(args.pretrained or config["model"]["pretrained"])
            if original.config != config["model"]["architecture"]:
                raise ValueError("Original and fine-tuned backbone architectures differ")
            pretrained_sha = loading["sha256"]
            print("Evaluating pretrained_global...", flush=True)
            scores = measure(GlobalReIDBaseline(original, 1), collection, mappings, config, catalog, device)
            reports.append(dict(name="pretrained_global", sha256=pretrained_sha, scores=scores))
            del original
        if settings != reference:
            raise ValueError("Checkpoints must use identical architecture and input preprocessing")
        source_sha = info.get("pretrained_loading", {}).get("sha256")
        if source_sha and source_sha != pretrained_sha:
            raise ValueError("Checkpoint was trained from different pretrained weights")
        for feature, encoder in (("global", GlobalReIDBaseline(model.backbone, 1)), ("fused", model)):
            name = f"checkpoint{index + 1}_epoch{info['epoch']}_{feature}"
            print(f"Evaluating {name}...", flush=True)
            scores = measure(encoder, collection, mappings, config, catalog, device)
            reports.append(dict(name=name, checkpoint=str(checkpoint), epoch=info["epoch"],
                                sha256=info["sha256"], scores=scores))
        del encoder, model
    result = dict(input=reference, evaluation_scope_fingerprints=scopes, results=reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Each cell is Rank-1 / mAP (%); global uses the backbone feature before CLIP projection.")
    print("task         " + " | ".join(report["name"] for report in reports))
    for task in TASKS:
        cells = [f"{report['scores'][task]['rank1_pct']:.2f}/{report['scores'][task]['mAP_pct']:.2f}"
                 for report in reports]
        print(f"{task:12} " + " | ".join(cells))
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
