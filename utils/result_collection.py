"""Collect auditable fixed-checkpoint evaluations without ranking experiments.

This module uses only the standard library. It never reads model weights, picks a
best epoch, averages protocols, or substitutes missing metrics with zero.
"""

from collections import defaultdict
import copy
import csv
from datetime import datetime, timezone
import glob
import hashlib
import json
import math
from pathlib import Path


_METRICS = {"Rank1": "rank1_percent", "Rank5": "rank5_percent", "Rank10": "rank10_percent",
            "mAP": "map_percent", "mINP": "minp_percent"}
_STATUSES = {"ok", "diagnostic", "pending", "invalid", "no_valid_queries"}


def resolve_report_paths(patterns):
    """Expand files, evaluation directories and glob patterns deterministically."""
    if isinstance(patterns, (str, Path)):
        patterns = [patterns]
    paths = set()
    for pattern in patterns:
        literal = Path(pattern)
        matches = [str(literal)] if literal.exists() else glob.glob(str(pattern), recursive=True)
        if not matches:
            raise FileNotFoundError(f"No evaluation report matches {pattern}")
        for match in matches:
            candidate = Path(match)
            if candidate.is_dir():
                found = list(candidate.rglob("evaluation.json"))
                if not found:
                    raise FileNotFoundError(f"No evaluation.json under {candidate}")
                paths.update(path.resolve() for path in found if path.is_file())
            elif candidate.is_file():
                paths.add(candidate.resolve())
    if not paths:
        raise ValueError("At least one evaluation report is required.")
    return sorted(paths, key=str)


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fraction(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite fraction in [0, 1].")


def _scored(row):
    metrics = row.get("metrics") or {}
    return row["status"] in {"ok", "diagnostic"} and bool(metrics.get("valid_queries", 0))


def _section(row, checkpoint):
    return "diagnostic_or_incomplete" if (row.get("diagnostic_subset") or row["status"] == "diagnostic"
        or not checkpoint["training_complete"] or checkpoint["limited_training"]) else "formal"


def _scope(row):
    scope = row.get("evaluation_scope_fingerprint")
    if scope:
        if not isinstance(scope, str):
            raise ValueError("evaluation_scope_fingerprint must be a string.")
        return scope
    if row["status"] in {"ok", "diagnostic", "no_valid_queries"}:
        raise ValueError("Evaluated rows require their actual query/gallery scope fingerprint.")
    # Unresolved entries carry no claim that actual image populations match.
    description = {key: row.get(key) for key in ("dataset", "task", "status", "protocol_fingerprint", "protocol_name", "protocol")}
    return "unresolved:" + hashlib.sha256(_canonical(description).encode("utf-8")).hexdigest()


def _validate_report(report, path):
    if not isinstance(report, dict) or report.get("format_version") != 1:
        raise ValueError(f"Unsupported evaluation report: {path}")
    if report.get("metric_scale") != "fraction" or not isinstance(report.get("rows"), list):
        raise ValueError(f"Report must contain fraction metrics and rows: {path}")
    checkpoint = report.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Report has no checkpoint metadata: {path}")
    experiment, sha = checkpoint.get("experiment_id"), checkpoint.get("sha256")
    if not isinstance(experiment, str) or not experiment or not isinstance(sha, str) or not sha:
        raise ValueError("Checkpoint experiment_id and sha256 must be nonempty strings.")
    for field in ("training_complete", "limited_training"):
        if not isinstance(checkpoint.get(field), bool):
            raise ValueError(f"Checkpoint {field} must be boolean.")
    for row in report["rows"]:
        if not isinstance(row, dict) or row.get("experiment_id") != experiment or row.get("checkpoint_sha256") != sha:
            raise ValueError(f"Row experiment/checkpoint does not match parent report: {path}")
        if not isinstance(row.get("dataset"), str) or not row["dataset"] or not isinstance(row.get("role"), str) or not row["role"]:
            raise ValueError("Rows need nonempty dataset and role labels.")
        if row.get("status") not in _STATUSES:
            raise ValueError(f"Unknown evaluation row status: {row.get('status')}")
        if not isinstance(row.get("diagnostic_subset"), bool):
            raise ValueError("diagnostic_subset must be explicitly boolean.")
        metrics = row.get("metrics")
        if row["status"] == "pending" and metrics is not None:
            raise ValueError("Pending rows cannot contain fabricated metrics.")
        if metrics is not None:
            if not isinstance(metrics, dict):
                raise ValueError("metrics must be a mapping or null.")
            _canonical(metrics)  # Reject NaN/Infinity anywhere, including CMC.
            for name in _METRICS:
                if name in metrics:
                    _fraction(metrics[name], name)
            valid = metrics.get("valid_queries", 0)
            if isinstance(valid, bool) or not isinstance(valid, int) or valid < 0:
                raise ValueError("valid_queries must be a nonnegative integer.")
        if _scored(row):
            for name in ("Rank1", "mAP"):
                if name not in metrics:
                    raise ValueError(f"Scored rows require {name}.")
            if not row.get("protocol_fingerprint"):
                raise ValueError("Scored rows require a protocol fingerprint.")
        _scope(row)
    return checkpoint


def _long_row(row, checkpoint):
    metrics = row.get("metrics") or {}
    table = {key: row.get(key, "") for key in ("experiment_id", "dataset", "task", "role", "status",
        "category_status", "domain_seen_in_training", "query_training_identity_overlap", "protocol_name",
        "protocol_fingerprint", "evaluation_scope_fingerprint", "comparison_scope", "result_section",
        "diagnostic_subset", "checkpoint_sha256", "reason")}
    table.update(training_complete=checkpoint["training_complete"], limited_training=checkpoint["limited_training"],
        normalization=checkpoint.get("input", {}).get("normalization", ""),
        num_query=metrics.get("num_query", row.get("full_num_query", "")),
        num_gallery=metrics.get("num_gallery", row.get("full_num_gallery", "")),
        valid_queries=metrics.get("valid_queries", ""),
        notes="; ".join(row.get("notes", [])), source_reports="; ".join(row["source_reports"]))
    for metric, column in _METRICS.items():
        table[column] = 100 * metrics[metric] if _scored(row) and metric in metrics else ""
    return table


def _markdown(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def _write_markdown(comparison, path):
    experiments = [entry["experiment_id"] for entry in comparison["experiments"]]
    rows = comparison["rows"]
    lines = ["# Fixed-checkpoint comparison", "", "All metric cells are Rank-1 / mAP in **percent (%)**. Missing, pending and invalid values are —.",
             "Actual query/gallery and protocol scope fingerprints define separate rows; no best-epoch selection or protocol averaging.", ""]
    for section, heading in (("formal", "Formal evaluation — completed training"),
                             ("diagnostic_or_incomplete", "DIAGNOSTIC / INCOMPLETE TRAINING — not formal benchmark results")):
        selected = [row for row in rows if row["result_section"] == section]
        if not selected:
            continue
        lines.extend([f"## {heading}", ""])
        roles = sorted({row["role"] for row in selected}, key=lambda role: (not role.startswith("source"), role))
        for role in roles:
            lines.extend([f"### {_markdown(role)}", ""])
            columns = ["Dataset", "Task", "Actual scope fingerprint", "Protocol"] + [f"{name} R1 / mAP (%)" for name in experiments] + ["Status / provenance"]
            lines.extend(["| " + " | ".join(_markdown(column) for column in columns) + " |",
                          "| " + " | ".join("---" for _ in columns) + " |"])
            grouped = defaultdict(dict)
            for row in selected:
                if row["role"] == role:
                    grouped[(row["dataset"], row.get("task") or "", row["comparison_scope"])][row["experiment_id"]] = row
            for key, entries in sorted(grouped.items()):
                first = next(iter(entries.values()))
                cells, details = [], []
                for experiment in experiments:
                    row = entries.get(experiment)
                    if row is None:
                        cells.append("—")
                        continue
                    metrics = row.get("metrics") or {}
                    cells.append(f"{100 * metrics['Rank1']:.2f} / {100 * metrics['mAP']:.2f}" if _scored(row) else "—")
                    detail = f"{experiment}: {row['status']}; category={row.get('category_status', 'unknown')}"
                    if row.get("reason"):
                        detail += "; " + row["reason"]
                    if row.get("notes"):
                        detail += "; " + "; ".join(row["notes"])
                    details.append(detail)
                values = [key[0], key[1] or "pending", key[2], first.get("protocol_name", "pending")] + cells + ["; ".join(details)]
                lines.append("| " + " | ".join(_markdown(value) for value in values) + " |")
            lines.append("")
    lines.extend(["## Checkpoint provenance", ""])
    for experiment in comparison["experiments"]:
        checkpoint = experiment["checkpoint"]
        lines.append(f"- {_markdown(experiment['experiment_id'])}: SHA256 `{checkpoint['sha256']}`; "
                     f"training_complete={checkpoint['training_complete']}; limited_training={checkpoint['limited_training']}; "
                     f"normalization={_markdown(checkpoint.get('input', {}).get('normalization', 'unspecified'))}.")
    lines.extend(["", "## Interpretation notes", ""] + ["- " + _markdown(note) for note in comparison["notes"]] + [""])
    path.write_text("\n".join(lines), encoding="utf-8")


def collect_reports(report_paths, output_dir):
    """Validate and collect one fixed checkpoint per experiment into three files."""
    paths = resolve_report_paths(report_paths)
    experiments, collected, scopes = {}, {}, {}
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        checkpoint = _validate_report(report, path)
        experiment = checkpoint["experiment_id"]
        if experiment in experiments:
            previous = experiments[experiment]["checkpoint"]
            if previous["sha256"] != checkpoint["sha256"]:
                raise ValueError(f"Experiment {experiment} uses different checkpoint SHA values; per-dataset epoch selection is forbidden.")
            if {key: value for key, value in previous.items() if key != "path"} != {key: value for key, value in checkpoint.items() if key != "path"}:
                raise ValueError(f"Conflicting checkpoint metadata for experiment {experiment}.")
            experiments[experiment]["report_paths"].append(str(path))
        else:
            experiments[experiment] = dict(experiment_id=experiment, checkpoint=copy.deepcopy(checkpoint), report_paths=[str(path)])
        for original in report["rows"]:
            row = copy.deepcopy(original)
            scope = _scope(row)
            key = (experiment, row["dataset"], row.get("task"), scope)
            scope_key = (row["dataset"], row.get("task"), scope)
            fingerprint = row.get("protocol_fingerprint")
            if scope_key in scopes and scopes[scope_key] != fingerprint:
                raise ValueError("The same actual evaluation scope has conflicting protocol fingerprints.")
            scopes[scope_key] = fingerprint
            if key in collected:
                previous = collected[key]
                fields = ("metrics", "status", "role", "diagnostic_subset", "protocol_name", "protocol_fingerprint",
                          "category_status", "domain_seen_in_training", "query_training_identity_overlap")
                if any(previous.get(field) != row.get(field) for field in fields):
                    raise ValueError(f"Conflicting duplicate evaluation row for {experiment}/{row['dataset']}/{row.get('task')}.")
                previous["source_reports"].append(str(path))
                previous["source_reasons"][str(path)] = row.get("reason", "")
                previous["notes"] = list(dict.fromkeys(previous.get("notes", []) + row.get("notes", [])))
                continue
            row.update(comparison_scope=scope, result_section=_section(row, checkpoint), source_reports=[str(path)],
                       source_reasons={str(path): row.get("reason", "")})
            collected[key] = row
    rows = sorted(collected.values(), key=lambda row: (row["result_section"], not row["role"].startswith("source"), row["role"],
                  row["dataset"], row.get("task") or "", row["comparison_scope"], row["experiment_id"]))
    entries = [experiments[name] for name in sorted(experiments)]
    notes = ["Each experiment uses exactly one checkpoint SHA across all datasets/tasks.",
             "Different protocol or actual query/gallery scope fingerprints are never averaged or aligned as one row.",
             "Pending/invalid/no-valid-query entries remain unscored; diagnostic or incomplete runs are separate from formal results.",
             "Seen/unseen categories, source/external roles, enrollment notes and preprocessing remain experiment-specific; the table does not establish a pure ablation or pretraining causal effect."]
    if len({_canonical(entry["checkpoint"].get("input", {})) for entry in entries}) > 1:
        notes.append("Checkpoint input preprocessing differs across experiments; retain this difference when interpreting comparisons.")
    if len({_canonical(entry["checkpoint"].get("model_name")) for entry in entries}) > 1:
        notes.append("Backbone implementations differ across experiments; differences are not attributable only to pretraining.")
    comparison = dict(format_version=1, generated_at=datetime.now(timezone.utc).isoformat(), metric_scale="fraction",
        table_metric_scale="percent", experiments=entries, rows=rows, notes=notes,
        summary=dict(input_reports=len(paths), experiments=len(entries), unique_rows=len(rows),
                     deduplicated_rows=sum(len(row["source_reports"]) - 1 for row in rows)))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    long_rows = [_long_row(row, experiments[row["experiment_id"]]["checkpoint"]) for row in rows]
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        if long_rows:
            writer = csv.DictWriter(stream, fieldnames=list(long_rows[0]))
            writer.writeheader()
            writer.writerows(long_rows)
    _write_markdown(comparison, output / "comparison.md")
    return comparison
