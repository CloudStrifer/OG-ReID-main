"""Build, audit and serialize dataset manifests without decoding images."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from .schema import (DatasetBundle, ManifestCollection, SampleRecord, excluded_match,
                     resolve_image, validate_camera_records)


def _readers():
    from .readers_whu_mars import read_whu_mars
    from .readers_msmt17 import read_msmt17
    from .readers_standard import (read_rgbnt201, read_rgbnt100, read_msvr310,
                                   read_veri, read_market1501)
    from .readers_special import (read_ipanda50, read_atrw, read_boat,
                                  read_seaturtleid2022, read_gzgc)
    return dict(rgbnt201=read_rgbnt201, rgbnt100=read_rgbnt100, msvr310=read_msvr310,
                veri=read_veri, market1501=read_market1501, ipanda50=read_ipanda50,
                atrw=read_atrw, boat=read_boat, seaturtleid2022=read_seaturtleid2022,
                gzgc=read_gzgc, whu_mars=read_whu_mars, msmt17=read_msmt17)


def build_collection(config_path, *, data_root=None, check_files=True):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("version") != 1:
        raise ValueError("Unsupported data config version")
    base = Path(data_root).resolve() if data_root else (config_path.parent / config["data_root"]).resolve()
    bundles, names = [], set()
    registry = _readers()
    for entry in config["datasets"]:
        name, role = entry["name"], entry["role"]
        if name in names or role not in {"source", "external"}:
            raise ValueError(f"Duplicate dataset or unknown role: {name}/{role}")
        names.add(name)
        root = (base / entry["root"]).resolve() if entry.get("root") else None
        reader = entry.get("reader")
        reason = None
        if not entry.get("enabled", True):
            reason = "Disabled in data configuration"
        elif not reader or root is None:
            reason = entry.get("pending_reason", "Dataset format/root not supplied")
        elif not root.is_dir():
            reason = f"Dataset root unavailable: {root}"
        if reason:
            bundle = DatasetBundle(name, str(root) if root else "", [],
                                   protocol={"role": role}, notes=[reason], pending=True)
        else:
            if reader not in registry:
                raise ValueError(f"Unknown reader: {reader}")
            spec = {**entry, "root": str(root),
                    "options": {"seed": config.get("seed", 1234), **(entry.get("options") or {})}}
            bundle = registry[reader](spec)
            if role == "external" and any(r.split == "train" for r in bundle.records):
                raise ValueError(f"External test source {name} returned training records")
            bundle.protocol["role"] = role
            bundle.protocol["reader_options"] = spec["options"]
            if entry.get("tasks") is not None:
                bundle.protocol["tasks"] = entry["tasks"]
        bundle.protocol["root_directory"] = entry.get("root")
        bundles.append(bundle)
    collection = ManifestCollection(bundles).rebuild_mappings()
    audit_collection(collection, check_files=check_files)
    return collection


def task_records(bundle, task):
    query_splits = set(task.get("query_splits", ["query"]))
    gallery_splits = set(task.get("gallery_splits", ["gallery"]))
    if "train" in query_splits or ("train" in gallery_splits and not task.get("allow_train_gallery", False)):
        raise ValueError("Training observations require an explicit enrollment-gallery protocol")
    def select(splits, modalities):
        modalities = {m.casefold() for m in modalities}
        return [r for r in bundle.records if r.split in splits and
                (not modalities or r.modality.casefold() in modalities)]
    return (select(query_splits, task.get("query_modalities", [])),
            select(gallery_splits, task.get("gallery_modalities", [])))


def audit_collection(collection, *, check_files=True):
    """Fail on malformed labels/leakage, while accepting explicit closed-set protocols."""
    summary = {"datasets": {}, "training": {}, "pending": {}}
    for bundle in collection.bundles:
        if bundle.pending:
            summary["pending"][bundle.name] = bundle.notes
            continue
        by_split = {s: [r for r in bundle.records if r.split == s]
                    for s in ("train", "query", "gallery")}
        for split, records in by_split.items():
            keys = [(r.sample_id, r.modality) for r in records]
            if len(keys) != len(set(keys)):
                raise ValueError(f"Duplicate observations in {bundle.name}/{split}")
        if bundle.protocol.get("role") == "external" and by_split["train"]:
            raise ValueError(f"External source entered training: {bundle.name}")
        train_ids = {r.identity_key for r in by_split["train"]}
        test_ids = {r.identity_key for r in by_split["query"] + by_split["gallery"]}
        if bundle.protocol.get("identity_overlap") == "disjoint_train_test" and train_ids & test_ids:
            raise ValueError(f"Training/test identity overlap in {bundle.name}")
        train_samples = {r.sample_id for r in by_split["train"]}
        train_images = {(r.path, r.bbox) for r in by_split["train"]}
        for split in ("query", "gallery"):
            overlap = train_samples & {r.sample_id for r in by_split[split]}
            physical_overlap = train_images & {(r.path, r.bbox) for r in by_split[split]}
            registration = (split == "gallery" and bundle.protocol.get("allow_train_gallery_overlap", False))
            if (overlap or physical_overlap) and not registration:
                raise ValueError(f"Training/{split} image overlap in {bundle.name}: {len(overlap)}")
        if any(record.dataset != bundle.name for record in bundle.records):
            raise ValueError(f"Record dataset mismatch in {bundle.name}")
        if check_files:
            checked = set()
            for record in bundle.records:
                if record.path not in checked:
                    if not resolve_image(record, bundle.root).is_file():
                        raise FileNotFoundError(f"Missing image: {bundle.root}/{record.path}")
                    checked.add(record.path)
        tasks = {}
        for task in bundle.protocol.get("tasks", []):
            if task["name"] in tasks:
                raise ValueError(f"Duplicate retrieval task: {bundle.name}/{task['name']}")
            query, gallery = task_records(bundle, task)
            validate_camera_records(query + gallery, {**bundle.protocol, **task})
            positives = defaultdict(list)
            for record in gallery:
                positives[record.identity_key].append(record)
            invalid = [q for q in query if not any(
                not excluded_match(q, g, {**bundle.protocol, **task})
                for g in positives[q.identity_key])]
            if not query or not gallery or invalid:
                raise ValueError(f"{bundle.name}/{task['name']}: empty retrieval task or "
                                 f"{len(invalid)} queries without legal positives")
            tasks[task["name"]] = {"queries": len(query), "gallery": len(gallery),
                                   "queries_without_positives": 0}
        summary["datasets"][bundle.name] = {
            "role": bundle.protocol.get("role"),
            "splits": {split: {"observations": len(records),
                       "identities": len({r.identity_key for r in records if not r.metadata.get("distractor")}),
                       "modalities": dict(sorted(Counter(r.modality for r in records).items()))}
                       for split, records in by_split.items()},
            "train_test_shared_identities": len(train_ids & test_ids),
            "protocol": bundle.protocol, "tasks": tasks, "notes": bundle.notes,
        }
    records = collection.train_records
    summary["training"] = {
        "observations": len(records), "identities": len(collection.identity_to_label),
        "categories": dict(sorted(Counter(r.category for r in records).items())),
        "modalities": dict(sorted(Counter(r.modality for r in records).items())),
        "domains": dict(sorted(Counter(r.dataset for r in records).items())),
    }
    return summary


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_collection(collection, output_dir, *, check_files=False):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = audit_collection(collection, check_files=check_files)
    entries = []
    for bundle in collection.bundles:
        directory = output / bundle.name
        directory.mkdir(exist_ok=True)
        for split in ("train", "query", "gallery"):
            with (directory / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
                for record in bundle.records:
                    if record.split == split:
                        stream.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        meta = {"name": bundle.name, "root": bundle.root, "pending": bundle.pending,
                "protocol": bundle.protocol, "notes": bundle.notes}
        _json(directory / "protocol.json", meta)
        entries.append(bundle.name)
    _json(output / "index.json", {"version": 1, "datasets": entries})
    _json(output / "mappings.json", {field: getattr(collection, field) for field in
          ("identity_to_label", "category_to_label", "modality_to_label", "domain_to_label")})
    _json(output / "summary.json", summary)
    return summary


def load_collection(output_dir, *, data_root=None, check_files=False):
    output = Path(output_dir)
    index = json.loads((output / "index.json").read_text(encoding="utf-8"))
    if index.get("version") != 1:
        raise ValueError("Unsupported manifest version")
    bundles = []
    for name in index["datasets"]:
        directory = output / name
        meta = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
        relative = meta["protocol"].get("root_directory")
        if data_root is not None and relative:
            meta["root"] = str((Path(data_root) / relative).resolve())
        records = []
        for split in ("train", "query", "gallery"):
            with (directory / f"{split}.jsonl").open(encoding="utf-8") as stream:
                records.extend(SampleRecord.from_dict(json.loads(line)) for line in stream if line.strip())
        bundles.append(DatasetBundle(records=records, **meta))
    collection = ManifestCollection(bundles).rebuild_mappings()
    persisted = json.loads((output / "mappings.json").read_text(encoding="utf-8"))
    for key, value in persisted.items():
        if getattr(collection, key) != value:
            raise ValueError(f"Saved mapping no longer matches manifest: {key}")
    audit_collection(collection, check_files=check_files)
    return collection
