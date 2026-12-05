"""Build portable train/query/gallery manifests; optionally decode smoke batches."""
import argparse
import json
from pathlib import Path

from datasets.unified import build_collection, load_collection, save_collection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data/unified.json")
    parser.add_argument("--data-root", help="Override the configured dataset parent directory")
    parser.add_argument("--output", default="manifests/step1")
    parser.add_argument("--load", action="store_true", help="Read existing manifests instead of rebuilding")
    parser.add_argument("--skip-file-check", action="store_true", help="Skip image existence checks (not recommended for first build)")
    parser.add_argument("--smoke", action="store_true", help="Decode one joint train batch and samples from every test task")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-instances", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    checked = not args.skip_file_check
    collection = (load_collection(args.output, data_root=args.data_root, check_files=checked)
                  if args.load else build_collection(args.config, data_root=args.data_root, check_files=checked))
    summary = save_collection(collection, args.output)
    print("dataset             train        query      gallery   identities(train)")
    for name, data in summary["datasets"].items():
        splits = data["splits"]
        print(f"{name:19s} {splits['train']['observations']:8d} {splits['query']['observations']:12d} "
              f"{splits['gallery']['observations']:12d} {splits['train']['identities']:8d}")
    for name, reasons in summary["pending"].items():
        print(f"PENDING {name}: {'; '.join(reasons)}")
    print("TRAIN", json.dumps(summary["training"], ensure_ascii=True))
    if args.smoke:
        from datasets import make_unified_dataloaders
        loaders = make_unified_dataloaders(collection, batch_size=args.batch_size,
                                          num_instances=args.num_instances,
                                          num_workers=args.num_workers, batches_per_epoch=2)
        import torch
        report = {"torch_version": torch.__version__, "train_batches": [], "test_tasks": {}}
        if loaders["train"] is not None:
            for batch in loaders["train"]:
                if not torch.isfinite(batch["images"]).all():
                    raise ValueError("Nonfinite train pixels")
                report["train_batches"].append({"shape": list(batch["images"].shape),
                    "identities": len(set(batch["identity_keys"])),
                    "categories": sorted({r.category for r in batch["records"]})})
            report["sampling_notes"] = loaders["sampler"].sampling_notes
        for dataset, tasks in loaders["tests"].items():
            report["test_tasks"][dataset] = {}
            for task_name, task in tasks.items():
                # Decode both sides, not just the first query batch.
                dataset_object = task["loader"].dataset
                indices = sorted({0, task["num_query"], len(dataset_object) - 1})
                shapes = [list(dataset_object[index]["images"].shape) for index in indices]
                report["test_tasks"][dataset][task_name] = {"num_query": task["num_query"],
                    "num_gallery": len(dataset_object) - task["num_query"], "decoded_shapes": shapes}
        Path(args.output, "smoke.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"SMOKE OK: {sum(len(t) for t in report['test_tasks'].values())} retrieval tasks")
    print(f"Manifests saved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
