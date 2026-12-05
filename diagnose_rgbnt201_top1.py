"""Reproduce the supplied epoch-25 RGBNT201 RGB-to-RGB ranking and audit its errors."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch

from datasets.unified import load_collection
from datasets.unified.schema import excluded_match
from train_baseline import make_image_transform
from utils.evaluation import (
    _FeatureCache, _hash_json, _record_signature, build_catalog, load_evaluation_model,
)
from utils.retrieval import _features, evaluate_retrieval


# From the supplied evaluation.json, including the ordered query/gallery signatures.
CHECKPOINT_SHA256 = "a8b2f3cb4085623954e8177c74770ac8c4cf2e1b6faf6c390218e059dd33f4f6"
SCOPE_SHA256 = "a1ebc95cacae000b9cb509ffc4ea0e31297b661cce17904472f278efb55606f7"
REFERENCE_MAP = 0.17942409416599334


class BackboneGlobal(torch.nn.Module):
    """Expose the trained backbone's CLS feature to the standard retrieval evaluator."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, images):
        return {"embedding": self.backbone(images)["global"]}


def rank_queries(query, gallery, protocol, query_features, gallery_features, chunk_size):
    queries = _features(query_features, len(query), "query")
    candidates = _features(gallery_features, len(gallery), "gallery")
    result = []
    for start in range(0, len(query), chunk_size):
        scores = queries[start:start + chunk_size] @ candidates.T
        orders = torch.argsort(scores, dim=1, descending=True, stable=True).tolist()
        for offset, order in enumerate(orders):
            q = query[start + offset]
            legal = [i for i in order if not excluded_match(q, gallery[i], protocol)]
            positives = [rank for rank, i in enumerate(legal, 1) if gallery[i].identity_key == q.identity_key]
            if not positives:
                raise ValueError(f"No legal positive for {q.path} in the supplied evaluation scope")
            first, best_positive = legal[0], legal[positives[0] - 1]
            top = gallery[first]
            negatives = [gallery[i] for i in legal if gallery[i].identity_key != q.identity_key]
            same_camera_negatives = sum(g.camera_id == q.camera_id for g in negatives)
            result.append(dict(
                query_path=q.path, query_pid=q.raw_pid, query_camera=q.camera_id,
                top1_path=top.path, top1_pid=top.raw_pid, top1_camera=top.camera_id,
                top1_same_camera=top.camera_id == q.camera_id, top1_cosine=float(scores[offset, first]),
                best_positive_path=gallery[best_positive].path, best_positive_camera=gallery[best_positive].camera_id,
                best_positive_rank=positives[0], best_positive_cosine=float(scores[offset, best_positive]),
                legal_negatives=len(negatives), same_camera_negatives=same_camera_negatives,
                ap=mean(k / rank for k, rank in enumerate(positives, 1)),
            ))
    return result


def summarize(rows):
    errors = [r for r in rows if r["best_positive_rank"] > 1]
    same = sum(r["top1_same_camera"] for r in errors)
    observed = 100 * same / len(errors) if errors else None
    # Condition on exactly the queries that had an error, averaging one fraction per query.
    baseline = (100 * mean(r["same_camera_negatives"] / r["legal_negatives"] for r in errors)
                if errors else None)
    return dict(queries=len(rows), hits=len(rows) - len(errors), errors=len(errors),
                rank1_pct=100 * (len(rows) - len(errors)) / len(rows),
                same_camera_errors=same, same_camera_errors_pct=observed,
                expected_same_camera_pct_if_random_negative=baseline,
                excess_percentage_points=observed - baseline if errors else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="logs/source9_full/checkpoint_last.pth")
    parser.add_argument("--manifests", help="Defaults to the manifest directory saved in the checkpoint")
    parser.add_argument("--data-root", help="Defaults to the data root saved in the checkpoint")
    parser.add_argument("--output", type=Path, default=Path("logs/rgbnt201_rgb_top1"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--compare-global", action="store_true",
                        help="Compare backbone-global and fused features under both camera filters")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    if device.type == "cpu":
        torch.backends.mkldnn.enabled = False
    model, config, mappings, info = load_evaluation_model(args.checkpoint, device)
    if info["epoch"] != 25 or info["sha256"] != CHECKPOINT_SHA256:
        parser.error(f"Expected the supplied epoch-25 checkpoint ({CHECKPOINT_SHA256}), "
                     f"got epoch {info['epoch']} ({info['sha256']})")
    collection = load_collection(args.manifests or config["manifests"], data_root=args.data_root or config["data_root"])
    collection.bundles = [b for b in collection.bundles if b.name == "rgbnt201"]
    entry, = build_catalog(collection, mappings, task_names=["rgbnt201/RGB_to_RGB"], include_cross_modal=False)
    query, gallery, protocol = entry["query_records"], entry["gallery_records"], entry["protocol"]
    scope = _hash_json(dict(protocol=protocol, query=_record_signature(query), gallery=_record_signature(gallery)))
    if scope != SCOPE_SHA256:
        parser.error(f"RGB-to-RGB query/gallery or protocol differs from evaluation.json (scope {scope})")
    transform = make_image_transform(config, train=False)
    batch_size = config["train"]["batch_size"]
    chunk_size = config.get("eval", {}).get("chunk_size", 128)
    if args.compare_global:
        results = []
        for feature_name, encoder in (("fused", model), ("global", BackboneGlobal(model.backbone))):
            cache = _FeatureCache(encoder, collection, mappings, device, transform, batch_size, 0)
            qf, gf = cache.get(query), cache.get(gallery)
            for label, rule in (("original", protocol), ("other_camera", dict(protocol, filter="same_camera"))):
                metrics = evaluate_retrieval(qf, gf, query, gallery, rule, chunk_size=chunk_size)
                results.append(dict(feature=feature_name, protocol=label, filter=rule["filter"],
                                    valid_queries=metrics["valid_queries"], rank1_pct=100 * metrics["Rank1"],
                                    mAP_pct=100 * metrics["mAP"]))
                print(f"{feature_name:6} {label:12} R1={100 * metrics['Rank1']:.2f}% "
                      f"mAP={100 * metrics['mAP']:.2f}% Q={metrics['valid_queries']}", flush=True)
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / "feature_comparison.json"
        path.write_text(json.dumps(dict(epoch=info["epoch"], checkpoint_sha256=info["sha256"], results=results),
                                   indent=2) + "\n", encoding="utf-8")
        print(f"Saved {path.resolve()}")
        return
    cache = _FeatureCache(model, collection, mappings, device, transform, batch_size, 0)
    print(f"Extracting RGB features for {len(query)} queries and {len(gallery)} gallery entries...", flush=True)
    rows = rank_queries(query, gallery, protocol, cache.get(query), cache.get(gallery), chunk_size)
    overall = summarize(rows)
    mean_ap = mean(r["ap"] for r in rows)
    report = dict(checkpoint_sha256=info["sha256"], epoch=info["epoch"], evaluation_scope_fingerprint=scope,
                  rank1_counts_match_reference=(overall["queries"], overall["hits"], overall["errors"]) == (836, 141, 695),
                  mAP_pct=100 * mean_ap, reference_mAP_pct=100 * REFERENCE_MAP, overall=overall,
                  by_query_camera={str(cam): summarize([r for r in rows if r["query_camera"] == cam])
                                   for cam in sorted({r["query_camera"] for r in rows})})
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "errors.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(r for r in rows if r["best_positive_rank"] > 1)
    summary = json.dumps(report, ensure_ascii=False, indent=2)
    (args.output / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"Saved summary.json and errors.csv to {args.output.resolve()}")


if __name__ == "__main__":
    main()
