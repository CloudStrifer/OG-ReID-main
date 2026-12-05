"""Evaluate every available source/external task using one fixed checkpoint."""
from argparse import ArgumentParser, BooleanOptionalAction
import copy
import json
from pathlib import Path

import torch

from datasets.unified import load_collection
from train_baseline import make_image_transform
from utils.evaluation import build_catalog, evaluate_suite, load_evaluation_model


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/evaluation/unified.json")
    parser.add_argument("--manifests")
    parser.add_argument("--data-root")
    parser.add_argument("--output")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--cross-modal", action=BooleanOptionalAction, default=None)
    parser.add_argument("--diagnostic", "--smoke", action="store_true")
    parser.add_argument("--max-queries", type=int)
    parser.add_argument("--max-gallery", type=int)
    parser.add_argument("--experiment-id")
    parser.add_argument("--list-tasks", action="store_true")
    args = parser.parse_args(argv)
    evaluation = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if evaluation.get("version") != 1:
        raise ValueError("Unsupported evaluation configuration version")
    if args.cpu_threads < 1:
        raise ValueError("cpu_threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cpu":
        torch.backends.mkldnn.enabled = False
    model, config, mappings, info = load_evaluation_model(args.checkpoint, device)
    if args.experiment_id:
        info["experiment_id"] = args.experiment_id
    manifests = args.manifests or config["manifests"]
    collection = load_collection(manifests, data_root=args.data_root or config.get("data_root"))
    datasets = args.datasets or evaluation.get("datasets")
    if datasets:
        unknown = set(datasets) - {bundle.name for bundle in collection.bundles}
        if unknown:
            raise ValueError(f"Unknown evaluation datasets: {sorted(unknown)}")
        collection = copy.copy(collection)
        collection.bundles = [bundle for bundle in collection.bundles if bundle.name in datasets]
    query_limit, gallery_limit = args.max_queries, args.max_gallery
    if args.diagnostic:
        query_limit = query_limit if query_limit is not None else 2
        gallery_limit = gallery_limit if gallery_limit is not None else 8
    if (query_limit is None) != (gallery_limit is None):
        raise ValueError("Set both --max-queries and --max-gallery")
    include_cross_modal = evaluation.get("include_cross_modal", True) if args.cross_modal is None else args.cross_modal
    tasks = args.tasks or evaluation.get("tasks") or None
    options = dict(include_cross_modal=include_cross_modal, task_names=tasks,
                   protocol_overrides=evaluation.get("protocol_overrides", {}))
    output = Path(args.output) if args.output else Path(args.checkpoint).resolve().parent / "evaluation"
    if args.list_tasks:
        catalog = build_catalog(collection, mappings, **options)
        serializable = [{key: value for key, value in row.items() if key not in {"query_records", "gallery_records"}}
                        for row in catalog]
        output.mkdir(parents=True, exist_ok=True)
        (output / "task_catalog.json").write_text(json.dumps(serializable, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for row in catalog:
            print(f"{row['dataset']}/{row['task'] or 'pending'}: {row['status']}, {row['role']}")
        return serializable
    batch_size = args.batch_size if args.batch_size is not None else evaluation["batch_size"]
    workers = args.num_workers if args.num_workers is not None else evaluation["num_workers"]
    if batch_size < 1 or workers < 0:
        raise ValueError("Evaluation batch_size must be positive and num_workers nonnegative")
    info["evaluation_manifest"] = str(Path(manifests).resolve())
    report = evaluate_suite(model, collection, mappings, device, transform=make_image_transform(config, train=False),
        checkpoint_info=info, output_dir=output, batch_size=batch_size, num_workers=workers,
        query_limit=query_limit, gallery_limit=gallery_limit, chunk_size=evaluation["chunk_size"],
        max_rank=evaluation["max_rank"], **options)
    print(f"Saved {report['summary']['evaluated_tasks']} task results and {report['summary']['pending_entries']} pending entries: {output}")
    return report


if __name__ == "__main__":
    main()
