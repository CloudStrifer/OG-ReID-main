"""Audit a retrieval protocol and the image geometry behind it, without a checkpoint.

This script answers three questions that a metric alone cannot answer:

1. How many legal positives does each query actually have under the manifest
   filter, and how many gallery items does the filter delete?  A protocol that
   deletes same-identity/same-camera items keeps same-camera *negative* items,
   so a model with any camera bias is punished maximally.
2. What Rank-1 / mAP would a random scorer obtain on exactly this query/gallery
   scope?  That is the only honest floor for interpreting a low number.
3. Do the training and evaluation images share a geometry (width/height/aspect)?
   ``resize`` to a square does not preserve aspect, so a train split of tight
   crops and a test split of wide frames cannot be compared at all.

Only the manifest reader and Pillow are used; no torch, no model, no GPU.

Usage::

    python diagnose_rgbnt201_protocol.py --manifests manifests/source9 --data-root data
    python diagnose_rgbnt201_protocol.py --manifests manifests/source9 --data-root data \
        --evaluation logs/source9_full/evaluation/evaluation.json --samples 300
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import statistics

from datasets.unified import load_collection
from datasets.unified.manifest import task_records
from datasets.unified.schema import excluded_match, resolve_image, validate_retrieval_protocol


def _summary(values):
    if not values:
        return None
    return dict(min=min(values), median=statistics.median(values), max=max(values),
                mean=sum(values) / len(values))


CURVE_RANKS = (1, 5, 10, 20, 50)


def chance_cmc(positives, candidates, rank):
    """Recall@rank of a random scorer, exact for a hypergeometric draw.

    A random scorer's probability of finding at least one of ``positives``
    relevant items in the top ``rank`` of ``candidates`` is one minus the chance
    that the first ``rank`` draws are all irrelevant.
    """
    if positives <= 0 or candidates <= 0:
        return 0.0
    irrelevant = candidates - positives
    if irrelevant < rank:
        return 1.0
    missed = 1.0
    for offset in range(int(rank)):
        missed *= (irrelevant - offset) / (candidates - offset)
    return 1.0 - missed


def protocol_statistics(bundle, task):
    """Per-query positive/excluded/negative counts for one task and one filter."""
    protocol = validate_retrieval_protocol({**bundle.protocol, **task, "dataset": bundle.name,
                                            "task_name": task["name"]})
    protocol.pop("tasks", None)
    query, gallery = task_records(bundle, task)
    filtering = protocol["filter"]
    by_identity, by_sample, by_camera = defaultdict(list), defaultdict(list), defaultdict(set)
    camera_total = Counter()
    for index, record in enumerate(gallery):
        by_identity[record.identity_key].append(index)
        by_sample[record.sample_id].append(index)
        by_camera[(record.dataset, record.camera_id)].add(index)
        camera_total[record.camera_id] += 1

    rows, no_legal = [], 0
    for record in query:
        same_identity = by_identity.get(record.identity_key, [])
        if filtering == "same_camera":
            excluded = by_camera[(record.dataset, record.camera_id)]
        else:
            candidates = set(same_identity) | set(by_sample.get(record.sample_id, ()))
            excluded = {index for index in candidates
                        if excluded_match(record, gallery[index], protocol)}
        positives = [index for index in same_identity if index not in excluded]
        candidates_total = len(gallery) - len(excluded)
        same_camera_same_identity = sum(1 for index in same_identity
                                        if gallery[index].camera_id == record.camera_id)
        rows.append(dict(
            identity=record.identity_key,
            camera=record.camera_id,
            positives=len(positives),
            excluded=len(excluded),
            candidates=candidates_total,
            # Legal negatives that still share the query camera: a camera-biased
            # scorer ranks exactly these first, so they cap its Rank-1.
            same_camera_negatives=camera_total[record.camera_id] - same_camera_same_identity,
            chance_rank1=len(positives) / candidates_total if candidates_total else 0.0,
        ))
        no_legal += int(not positives)

    aggregate = dict(
        task=f"{bundle.name}/{task['name']}",
        filter=filtering,
        query=len(query),
        gallery=len(gallery),
        identities=len({record.identity_key for record in query}),
        queries_without_legal_positive=no_legal,
        positives=_summary([row["positives"] for row in rows]),
        excluded_per_query=_summary([row["excluded"] for row in rows]),
        candidates_per_query=_summary([row["candidates"] for row in rows]),
        same_camera_negatives_per_query=_summary([row["same_camera_negatives"] for row in rows]),
        chance_rank1_percent=100 * sum(row["chance_rank1"] for row in rows) / len(rows) if rows else None,
        chance_cmc_percent={rank: 100 * sum(chance_cmc(row["positives"], row["candidates"], rank)
                                            for row in rows) / len(rows) for rank in CURVE_RANKS} if rows else None,
        identity_query_counts=_summary([count for count in
                                        Counter(row["identity"] for row in rows).values()]),
    )
    return aggregate, rows


def geometry(bundle, samples, seed_note=""):
    """Width/height/aspect statistics per split, sampled lazily with Pillow."""
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow is a data prerequisite
        return {"skipped": "Pillow is not installed"}
    report = {}
    for split in ("train", "query", "gallery"):
        records = [record for record in bundle.records
                   if record.split == split and record.modality == "RGB"]
        if not records:
            continue
        step = max(1, len(records) // samples)
        chosen = records[::step][:samples]
        widths, heights, ratios, failures = [], [], [], 0
        for record in chosen:
            try:
                with Image.open(resolve_image(record, bundle.root)) as image:
                    width, height = image.size
            except (OSError, ValueError):
                failures += 1
                continue
            widths.append(width)
            heights.append(height)
            ratios.append(width / height if height else 0.0)
        if not widths:
            continue
        report[split] = dict(
            observations=len(records), sampled=len(widths), unreadable=failures,
            width=_summary(widths), height=_summary(heights), aspect_width_over_height=_summary(ratios),
            portrait_percent=100 * sum(ratio < 0.9 for ratio in ratios) / len(ratios),
            square_percent=100 * sum(0.9 <= ratio <= 1.111 for ratio in ratios) / len(ratios),
            landscape_percent=100 * sum(ratio > 1.111 for ratio in ratios) / len(ratios),
        )
    return report


def reported_metrics(path, task):
    """Read one task's reported metrics from an evaluation.json, if supplied."""
    if not path or not Path(path).is_file():
        return None
    for row in json.loads(Path(path).read_text(encoding="utf-8")).get("rows", []):
        if f"{row.get('dataset')}/{row.get('task')}" == task and row.get("metrics"):
            metrics = row["metrics"]
            return dict(rank1_percent=100 * metrics["Rank1"], map_percent=100 * metrics["mAP"],
                        minp_percent=100 * metrics["mINP"],
                        cmc_percent={rank: 100 * metrics["cmc"][rank - 1] for rank in CURVE_RANKS
                                     if rank <= len(metrics.get("cmc", []))})
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifests", required=True, help="Manifest directory, e.g. manifests/source9")
    parser.add_argument("--data-root", help="Dataset root; enables the image geometry audit")
    parser.add_argument("--datasets", nargs="+", default=["rgbnt201"],
                        help="Datasets to audit; extra ones show whether geometry is an outlier")
    parser.add_argument("--samples", type=int, default=200, help="Images sampled per split for geometry")
    parser.add_argument("--evaluation", help="Optional evaluation.json to compare against")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args(argv)

    collection = load_collection(args.manifests, data_root=args.data_root)
    available = {bundle.name for bundle in collection.bundles}
    unknown = set(args.datasets) - available
    if unknown:
        parser.error(f"Unknown datasets {sorted(unknown)}; available={sorted(available)}")

    payload = {"manifests": str(Path(args.manifests).resolve()), "tasks": [], "geometry": {}}
    print(f"{'task':30} {'Q':>6} {'G':>6} {'IDs':>5} {'pos/query':>22} "
          f"{'excl':>5} {'cand':>6} {'same-cam neg':>12} {'chance R1':>9} {'reported R1':>11}")
    for bundle in collection.bundles:
        if bundle.name not in args.datasets or bundle.pending:
            continue
        tasks = bundle.protocol.get("tasks", [])
        for task in tasks:
            aggregate, _rows = protocol_statistics(bundle, task)
            reported = reported_metrics(args.evaluation, aggregate["task"])
            aggregate["reported"] = reported
            payload["tasks"].append(aggregate)
            positives = aggregate["positives"] or {}
            reported_cell = f"{reported['rank1_percent']:9.2f}%" if reported else f"{'n/a':>10}"
            print(f"{aggregate['task']:30} {aggregate['query']:6d} {aggregate['gallery']:6d} "
                  f"{aggregate['identities']:5d} "
                  f"{positives.get('min', 0):7d}/{positives.get('median', 0):6.1f}/{positives.get('max', 0):6.0f} "
                  f"{aggregate['excluded_per_query']['median']:5.1f} "
                  f"{aggregate['candidates_per_query']['median']:6.1f} "
                  f"{aggregate['same_camera_negatives_per_query']['median']:12.1f} "
                  f"{aggregate['chance_rank1_percent']:8.2f}% "
                  f"{reported_cell:>11}")
            if aggregate["queries_without_legal_positive"]:
                print(f"  WARNING {aggregate['task']}: "
                      f"{aggregate['queries_without_legal_positive']} queries have no legal positive")
        if args.data_root:
            payload["geometry"][bundle.name] = geometry(bundle, args.samples)

    print()
    print("positives/query = legal positives after the manifest filter (min/median/max).")
    print("excl = gallery items deleted per query; cand = remaining ranking pool.")
    print("same-cam neg = legal negatives that still share the query camera;")
    print("  a camera-biased scorer ranks these first, which makes its Rank-1 collapse.")
    print("chance R1 = Rank-1 of a random scorer on this exact scope.")

    compared = [task for task in payload["tasks"] if task.get("reported") and task.get("chance_cmc_percent")]
    if compared:
        print()
        print("Rank-1 is only interpretable next to the random baseline on the same scope.")
        print("Each cell is observed/random = excess multiple; near 1.0x means chance level.")
        print(f"{'task':28} " + " ".join(f"{'R' + str(rank):>18}" for rank in CURVE_RANKS))
        for task in compared:
            reported = task["reported"]["cmc_percent"]
            cells = []
            for rank in CURVE_RANKS:
                chance = task["chance_cmc_percent"][rank]
                observed = reported.get(rank, reported.get(str(rank)))
                cells.append(f"{observed:6.1f}/{chance:5.1f}={observed / chance:5.1f}x"
                             if observed is not None and chance else f"{'n/a':>18}")
            print(f"{task['task']:28} " + " ".join(f"{cell:>18}" for cell in cells))
    if payload["geometry"]:
        print()
        print(f"{'dataset/split':26} {'n':>7} {'W med':>7} {'H med':>7} {'aspect med':>11} "
              f"{'min aspect':>10} {'max aspect':>10} {'portrait%':>9}")
        for name, splits in payload["geometry"].items():
            for split, stats in splits.items():
                if not isinstance(stats, dict) or "width" not in stats:
                    continue
                print(f"{name + '/' + split:26} {stats['observations']:7d} "
                      f"{stats['width']['median']:7.1f} {stats['height']['median']:7.1f} "
                      f"{stats['aspect_width_over_height']['median']:11.2f} "
                      f"{stats['aspect_width_over_height']['min']:10.2f} "
                      f"{stats['aspect_width_over_height']['max']:10.2f} "
                      f"{stats['portrait_percent']:8.1f}%")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved {args.output.resolve()}")
    return payload


if __name__ == "__main__":
    main()
