"""Fixed-model evaluation catalogs, shared feature extraction and auditable tables.

Every task forwards images through one unchanged model. No memory bank, optimizer
or episode is constructed. JSON metrics remain fractions; human tables use %.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets.unified.manifest import task_records
from datasets.unified.schema import (excluded_match, validate_retrieval_protocol,
                                     validate_temporal_records, validate_camera_records)
from datasets.unified.torch_data import UnifiedImageDataset, collate_unified_batch
from processor.baseline import _check_model_state
from utils.retrieval import evaluate_retrieval, extract_features


def _hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def _identities(records):
    return {record.identity_key for record in records if not record.metadata.get("distractor")}


def _record_key(record):
    return (record.dataset, record.sample_id, record.path, record.modality, record.bbox)


def _record_signature(records):
    return [[record.dataset, record.sample_id, record.path, record.bbox, record.modality,
             record.identity_key, record.camera_id, record.scene_id, record.group_id,
             record.timestamp, record.metadata] for record in records]


def describe_checkpoint(config, *, path, sha256, size_bytes, epoch, global_step, pretrained_loading=None):
    """Metadata shared by pinned standalone loading and just-saved training runs."""
    runtime = config.get("runtime", {})
    limited = bool(runtime.get("limited_training") or runtime.get("smoke") or runtime.get("max_steps_per_epoch"))
    target = config.get("train", {}).get("epochs")
    local = config.get("idpel", {})
    normalization = config["input"].get("normalization", "imagenet" if config["model"]["name"] == "imagenet_vit_b16" else "clip")
    return dict(path=str(Path(path).resolve()), sha256=sha256, size_bytes=size_bytes,
        epoch=epoch, global_step=global_step, target_epochs=target,
        training_complete=bool(isinstance(target, int) and not isinstance(target, bool) and target > 0 and
                               epoch >= target and global_step > 0 and not limited),
        limited_training=limited, model_name=config["model"]["name"], input={**config["input"], "normalization": normalization},
        seed=config.get("seed"), pretrained_loading=copy.deepcopy(pretrained_loading or {}),
        experiment_id=config.get("experiment", {}).get("id", Path(path).parent.name),
        inference_uses_memory=False, inference_uses_adaptation=False,
        modules={"idpel": bool(local.get("enabled")), "reliability": bool(local.get("enabled") and local.get("reliability_enabled", True)),
                 "cmsem_training": bool(config.get("cmsem", {}).get("enabled")),
                 "fmeg_training": bool(config.get("fmeg", {}).get("enabled")),
                 "inner_loop_training": bool(config.get("fmeg", {}).get("enabled") and config["fmeg"].get("inner_loop", True))})


def hash_file(path):
    digest, size = hashlib.sha256(), 0
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def load_evaluation_model(checkpoint_path, device="cpu"):
    """Load one pinned checkpoint file handle, ignoring all train-only extra state."""
    from argparse import Namespace
    from train_baseline import backbone_class, configure_idpel, make_reid_model, make_image_transform
    checkpoint_path = Path(checkpoint_path).resolve()
    digest, size = hashlib.sha256(), 0
    with checkpoint_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=False)
    if not isinstance(state, Mapping) or state.get("format_version") != 1:
        raise ValueError("Unsupported evaluation checkpoint format")
    for key in ("model", "config", "mappings", "epoch", "global_step"):
        if key not in state:
            raise ValueError(f"Checkpoint is missing {key}")
    config, mappings = copy.deepcopy(state["config"]), copy.deepcopy(state["mappings"])
    required_maps = ("identity_to_label", "category_to_label", "modality_to_label", "domain_to_label")
    if not isinstance(mappings, Mapping) or any(not isinstance(mappings.get(key), Mapping) for key in required_maps):
        raise ValueError("Checkpoint must record the four training-label mappings")
    for name in required_maps:
        values = list(mappings[name].values())
        if any(not isinstance(value, int) or isinstance(value, bool) for value in values) or sorted(values) != list(range(len(values))):
            raise ValueError(f"Checkpoint {name} is not a contiguous unique label mapping")
    if not mappings["identity_to_label"]:
        raise ValueError("Checkpoint has no trained identity classifier mapping")
    if "architecture" not in config.get("model", {}):
        raise ValueError("Checkpoint must record its visual architecture for standalone evaluation")
    for key in ("epoch", "global_step"):
        value = state[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Checkpoint {key} must be a nonnegative integer")
    local = configure_idpel(config, Namespace(idpel_mode=None, cue_weight=None, cue_warmup_epochs=None))
    backbone = backbone_class(config)(**config["model"]["architecture"])
    model = make_reid_model(backbone, len(mappings["identity_to_label"]), local)
    _check_model_state(model, state["model"])
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    transform = make_image_transform(config, train=False)  # Validate the recorded preprocessing.
    extra = state.get("extra") or {}
    info = describe_checkpoint(config, path=checkpoint_path, sha256=digest.hexdigest(), size_bytes=size,
        epoch=state["epoch"], global_step=state["global_step"], pretrained_loading=extra.get("pretrained_loading", {}))
    return model, config, mappings, info


def _task_specs(bundle, include_cross_modal):
    tasks = copy.deepcopy(bundle.protocol.get("tasks", []))
    if not tasks and any(record.split == "query" for record in bundle.records):
        modalities = sorted({record.modality for record in bundle.records if record.split == "query"})
        tasks = [dict(name=f"{m}_to_{m}", query_modalities=[m], gallery_modalities=[m]) for m in modalities]
    if include_cross_modal:
        query_modes = sorted({record.modality for record in bundle.records if record.split == "query"})
        gallery_modes = sorted({record.modality for record in bundle.records if record.split == "gallery"})
        names = {task["name"] for task in tasks}
        for query_mode in query_modes:
            for gallery_mode in gallery_modes:
                name = f"{query_mode}_to_{gallery_mode}"
                if query_mode != gallery_mode and name not in names:
                    tasks.append(dict(name=name, query_modalities=[query_mode], gallery_modalities=[gallery_mode]))
                    names.add(name)
    return tasks


def build_catalog(collection, training_mappings, *, include_cross_modal=True, task_names=None, protocol_overrides=None):
    """Describe every actual/pending dataset against this checkpoint's training maps."""
    selected = set(task_names) if task_names else None
    train_domains = set(training_mappings.get("domain_to_label", {}))
    train_categories = set(training_mappings.get("category_to_label", {}))
    train_identities = set(training_mappings.get("identity_to_label", {}))
    catalog, available, applied_overrides = [], set(), set()
    protocol_overrides = protocol_overrides or {}
    allowed_override_fields = {"filter", "time_window_seconds", "time_value_format", "time_field", "time_group_fields",
                               "protocol_name", "official_temporal_filter_pending"}
    for key, override in protocol_overrides.items():
        if not isinstance(override, Mapping) or set(override) - allowed_override_fields:
            raise ValueError(f"Only explicit retrieval filters/temporal settings may be overridden: {key}")
    for bundle in collection.bundles:
        declared = bundle.protocol.get("role", "external")
        role = "source_test" if bundle.name in train_domains else "external_test"
        base = dict(dataset=bundle.name, configured_role=declared, role=role,
                    domain_seen_in_training=bundle.name in train_domains, notes=list(bundle.notes))
        if bundle.pending:
            catalog.append({**base, "task": None, "status": "pending",
                "role": "source_pending" if declared == "source" else "external_pending",
                "reason": "; ".join(bundle.notes) or "Dataset/format/protocol pending",
                "categories": [], "seen_categories": [], "unseen_categories": [],
                "category_status": "unknown", "query_records": [], "gallery_records": [], "protocol": copy.deepcopy(bundle.protocol)})
            continue
        tasks = _task_specs(bundle, include_cross_modal)
        if not tasks:
            catalog.append({**base, "task": None, "status": "pending", "reason": "No query/gallery evaluation protocol",
                "categories": [], "seen_categories": [], "unseen_categories": [], "category_status": "unknown",
                "query_records": [], "gallery_records": [], "protocol": copy.deepcopy(bundle.protocol)})
        for task in tasks:
            task_name = f"{bundle.name}/{task['name']}"
            if task_name in available:
                raise ValueError(f"Duplicate evaluation task: {task_name}")
            available.add(task_name)
            if selected is not None and task_name not in selected:
                continue
            query, gallery = task_records(bundle, task)
            protocol = {**bundle.protocol, **task, "dataset": bundle.name, "task_name": task["name"]}
            protocol.pop("tasks", None)
            for override_key in (bundle.name, task_name):
                if override_key in protocol_overrides:
                    protocol.update(protocol_overrides[override_key])
                    applied_overrides.add(override_key)
            protocol = validate_retrieval_protocol(protocol)
            validate_temporal_records(query + gallery, protocol)
            validate_camera_records(query + gallery, protocol)
            training_records = [r for r in bundle.records if r.split == "train"]
            train_samples = {r.sample_id for r in training_records}
            train_images = {(r.path, r.bbox) for r in training_records}
            overlaps_training = lambda r: r.sample_id in train_samples or (r.path, r.bbox) in train_images
            if any(overlaps_training(r) or r.split == "train" for r in query):
                raise ValueError("Training images cannot occur in the query set")
            enrollment = any(overlaps_training(r) or r.split == "train" for r in gallery)
            if enrollment and not (protocol.get("allow_train_gallery", False) or protocol.get("allow_train_gallery_overlap", False)):
                raise ValueError("Training gallery requires explicit enrollment authorization")
            categories = sorted({record.category for record in query + gallery})
            seen = sorted(set(categories) & train_categories)
            unseen = sorted(set(categories) - train_categories)
            category_status = "mixed_seen_unseen" if seen and unseen else "seen" if seen else "unseen" if unseen else "unknown"
            query_ids, gallery_ids = _identities(query), _identities(gallery)
            query_modes, gallery_modes = sorted({r.modality for r in query}), sorted({r.modality for r in gallery})
            modality_mode = ("same_modality_single_image" if query_modes == gallery_modes and len(query_modes) == 1 else
                             "cross_modality_single_image" if len(query_modes) == len(gallery_modes) == 1 else "mixed_modality_single_image_pool")
            pending_filter = bool(protocol.get("official_temporal_filter_pending"))
            enrollment = enrollment or protocol.get("enrollment") in {"official_train", "train", "train_gallery"}
            protocol_status = ("custom_pending_official_filter" if pending_filter else
                "custom_closed_set_enrollment" if enrollment else "custom" if
                protocol.get("type") == "custom" or bundle.name in {"boat", "seaturtleid2022", "gzgc"} else "manifest_defined")
            notes = list(base["notes"])
            if pending_filter:
                notes.append("Custom retrieval only; official temporal-neighbor rule/threshold is pending")
            if enrollment:
                notes.append("Explicit known-identity enrollment: training images occur in gallery")
            if query_ids & train_identities:
                notes.append("Query identities overlap training identities; not an unseen-identity protocol")
            catalog.append({**base, "notes": notes, "task": task["name"],
                "status": "ready" if query and gallery else "pending", "reason": "" if query and gallery else "Empty query or gallery selection",
                "categories": categories, "seen_categories": seen, "unseen_categories": unseen, "category_status": category_status,
                "identity_overlap_protocol": protocol.get("identity_overlap", "unspecified"),
                "query_training_identity_overlap": len(query_ids & train_identities),
                "gallery_training_identity_overlap": len(gallery_ids & train_identities),
                "query_identities": len(query_ids), "gallery_identities": len(gallery_ids),
                "query_category_counts": dict(sorted(Counter(r.category for r in query).items())),
                "query_modalities": query_modes, "gallery_modalities": gallery_modes,
                "modality_mode": modality_mode, "input_mode": "single_image",
                "protocol_status": protocol_status,
                "protocol_name": protocol.get("protocol_name", f"{bundle.name}/{task['name']}:{protocol.get('filter', 'self')}"),
                "protocol_fingerprint": _hash_json(protocol),
                "query_records": query, "gallery_records": gallery, "protocol": protocol})
    if selected is not None and selected - available:
        raise ValueError(f"Unavailable evaluation tasks: {sorted(selected - available)}")
    if set(protocol_overrides) - applied_overrides:
        raise ValueError(f"Protocol override did not match a selected ready task: {sorted(set(protocol_overrides) - applied_overrides)}")
    return catalog


def _diagnostic_records(query, gallery, protocol, query_limit, gallery_limit):
    if query_limit is None and gallery_limit is None:
        return query, gallery, False
    if (query_limit is None or gallery_limit is None or query_limit < 1 or gallery_limit < 1 or
            isinstance(query_limit, bool) or isinstance(gallery_limit, bool)):
        raise ValueError("Set both positive diagnostic query/gallery limits")
    chosen, used = [], set()
    for record in query:
        if record.identity_key not in used:
            chosen.append(record)
            used.add(record.identity_key)
            if len(chosen) == query_limit:
                break
    if len(chosen) < query_limit:
        chosen_keys = {_record_key(r) for r in chosen}
        chosen.extend(r for r in query if _record_key(r) not in chosen_keys)
        chosen = chosen[:query_limit]
    mandatory = set()
    for record in chosen:
        positive = next((g for g in gallery if g.identity_key == record.identity_key and
                         not excluded_match(record, g, protocol)), None)
        if positive is not None:
            mandatory.add(_record_key(positive))
    if len(mandatory) > gallery_limit:
        raise ValueError("Diagnostic gallery limit cannot retain the required positives")
    keep = set(mandatory)
    for record in gallery:
        if len(keep) >= gallery_limit:
            break
        keep.add(_record_key(record))
    return chosen, [r for r in gallery if _record_key(r) in keep], True


class _FeatureCache:
    def __init__(self, model, collection, mappings, device, transform, batch_size, num_workers):
        self.model, self.collection, self.mappings = model, collection, mappings
        self.device, self.transform = device, transform
        self.batch_size, self.num_workers = batch_size, num_workers
        self.features = {}
        self.extracted_images = 0

    def get(self, records):
        missing, keys = [], set()
        for record in records:
            key = _record_key(record)
            if key not in self.features and key not in keys:
                missing.append(record)
                keys.add(key)
        if missing:
            dataset = UnifiedImageDataset(missing, self.collection.dataset_roots, transform=self.transform,
                **{key: self.mappings[key] for key in ("identity_to_label", "category_to_label", "modality_to_label", "domain_to_label")})
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers,
                collate_fn=collate_unified_batch, pin_memory=torch.device(self.device).type == "cuda")
            values, loaded = extract_features(self.model, loader, self.device)
            for row, record in zip(values, loaded):
                self.features[_record_key(record)] = row
            self.extracted_images += len(loaded)
        return torch.stack([self.features[_record_key(record)] for record in records])


def evaluate_suite(model, collection, mappings, device, *, transform, checkpoint_info, output_dir,
                   batch_size=64, num_workers=0, query_limit=None, gallery_limit=None,
                   include_cross_modal=True, task_names=None, max_rank=50, chunk_size=128, protocol_overrides=None):
    catalog = build_catalog(collection, mappings, include_cross_modal=include_cross_modal, task_names=task_names,
                            protocol_overrides=protocol_overrides)
    cache = _FeatureCache(model, collection, mappings, device, transform, batch_size, num_workers)
    rows = []
    for entry in catalog:
        query, gallery = entry["query_records"], entry["gallery_records"]
        row = {key: copy.deepcopy(value) for key, value in entry.items() if key not in {"query_records", "gallery_records"}}
        row.update(metrics=None, diagnostic_subset=False, full_num_query=len(query), full_num_gallery=len(gallery),
                   checkpoint_sha256=checkpoint_info["sha256"], experiment_id=checkpoint_info.get("experiment_id", "unspecified"))
        if entry["status"] == "ready":
            query, gallery, limited = _diagnostic_records(query, gallery, entry["protocol"], query_limit, gallery_limit)
            query_features, gallery_features = cache.get(query), cache.get(gallery)
            metrics = evaluate_retrieval(query_features, gallery_features, query, gallery, entry["protocol"],
                max_rank=max_rank, chunk_size=chunk_size)
            row.update(metrics=metrics, diagnostic_subset=limited,
                status="diagnostic" if limited else "ok" if metrics["valid_queries"] else "no_valid_queries",
                evaluation_scope_fingerprint=_hash_json(dict(protocol=entry["protocol"],
                    query=_record_signature(query), gallery=_record_signature(gallery))))
            if not metrics["valid_queries"]:
                row["status"], row["reason"] = "no_valid_queries", "No query has a legal positive after protocol filtering"
            print(f"EVAL {entry['dataset']}/{entry['task']} [{row['status']}] "
                  f"R1={metrics['Rank1']*100:.2f}% mAP={metrics['mAP']*100:.2f}% "
                  f"Q={metrics['num_query']} G={metrics['num_gallery']}", flush=True)
        rows.append(row)
    report = dict(format_version=1, generated_at=datetime.now(timezone.utc).isoformat(),
        checkpoint=copy.deepcopy(checkpoint_info), rows=rows,
        metric_scale="fraction", table_metric_scale="percent", similarity="cosine",
        feature_cache=dict(unique_images=cache.extracted_images, scope="this fixed checkpoint and preprocessing only"),
        summary=dict(evaluated_tasks=sum(r["metrics"] is not None for r in rows),
                     pending_entries=sum(r["status"] == "pending" for r in rows),
                     diagnostic_subset=any(r["diagnostic_subset"] for r in rows)),
        notes=["All rows use one fixed checkpoint; no memory, optimizer or test-time adaptation.",
               "Same/cross modality tasks consume one image per forward; none is three-image fusion.",
               "Diagnostic subsets retain legal positives using labels and are not full-benchmark results.",
               "Pending entries have no fabricated metrics; custom protocols remain explicitly labeled."])
    write_report(report, output_dir)
    return report


def _table_rows(report):
    for row in report["rows"]:
        metrics = row.get("metrics") or {}
        scored = row["status"] in {"ok", "diagnostic"} and bool(metrics.get("valid_queries"))
        yield dict(experiment_id=row.get("experiment_id", report["checkpoint"].get("experiment_id", "")),
            dataset=row["dataset"], task=row.get("task") or "", role=row["role"], status=row["status"],
            category_status=row.get("category_status", "unknown"),
            query_training_identity_overlap=row.get("query_training_identity_overlap", ""),
            protocol_name=row.get("protocol_name", ""), protocol_status=row.get("protocol_status", "pending"),
            query_modalities="/".join(row.get("query_modalities", [])), gallery_modalities="/".join(row.get("gallery_modalities", [])),
            num_query=metrics.get("num_query", row.get("full_num_query", 0)), num_gallery=metrics.get("num_gallery", row.get("full_num_gallery", 0)),
            valid_queries=metrics.get("valid_queries", ""), skipped_queries=metrics.get("skipped_queries", ""),
            query_identities=row.get("query_identities", ""), gallery_identities=row.get("gallery_identities", ""),
            rank1_percent=100*metrics["Rank1"] if scored else "", rank5_percent=100*metrics["Rank5"] if scored else "",
            rank10_percent=100*metrics["Rank10"] if scored else "", map_percent=100*metrics["mAP"] if scored else "",
            minp_percent=100*metrics["mINP"] if scored else "", diagnostic_subset=row.get("diagnostic_subset", False),
            limited_training=report["checkpoint"].get("limited_training", True),
            training_complete=report["checkpoint"].get("training_complete", False),
            checkpoint_sha256=row.get("checkpoint_sha256", report["checkpoint"]["sha256"]),
            evaluation_scope_fingerprint=row.get("evaluation_scope_fingerprint", ""),
            reason=row.get("reason", ""), notes="; ".join(row.get("notes", [])))


def _markdown(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def write_report(report, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rows = list(_table_rows(report))
    with (output / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    checkpoint = report["checkpoint"]
    lines = ["# 逐数据集评测结果", "", f"固定 checkpoint：`{checkpoint['sha256']}`。所有指标列为百分数。", "",
             f"训练完成：{checkpoint.get('training_complete', False)}；短跑训练：{checkpoint.get('limited_training', True)}；"
             f"诊断子集：{report['summary']['diagnostic_subset']}。", "",
             "| 数据集 | 任务 | 角色 | 类别 | 状态 | Q / G | Rank-1 (%) | mAP (%) | 协议 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        number = lambda key: f"{row[key]:.2f}" if isinstance(row[key], (int, float)) else "—"
        lines.append("| " + " | ".join(_markdown(value) for value in (row["dataset"], row["task"] or "—", row["role"],
            row["category_status"], row["status"], f"{row['num_query']} / {row['num_gallery']}",
            number("rank1_percent"), number("map_percent"), row["protocol_status"])) + " |")
    lines.extend(["", "## 协议与待补充事项", ""])
    for row in rows:
        detail = "; ".join(value for value in (row["reason"], row["notes"]) if value)
        if detail:
            lines.append(f"- {_markdown(row['dataset'])}/{_markdown(row['task'] or 'pending')}：{_markdown(detail)}")
    lines.extend(["", "同一数据集不同模态任务分别报告；单图模态池不代表三图联合融合。",
                  "诊断子集、未完成训练与自定义协议需保留上述标记；缺失数据的指标留空。", ""])
    (output / "results.md").write_text("\n".join(lines), encoding="utf-8")
