"""Portable, explicit records for single-observation ReID datasets."""
from dataclasses import asdict, dataclass, field
from collections.abc import Mapping
from datetime import datetime, timezone
import math
from numbers import Real
from pathlib import Path, PurePosixPath
from typing import Any


@dataclass(frozen=True)
class SampleRecord:
    dataset: str
    category: str
    raw_pid: str
    path: str
    split: str
    modality: str = "RGB"
    camera_id: str | int | None = None
    scene_id: str | int | None = None
    view_id: str | int | None = None
    group_id: str | None = None
    source_image_id: str | None = None
    timestamp: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    sample_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.split not in {"train", "query", "gallery"}:
            raise ValueError(f"Unsupported split: {self.split}")
        if not all((self.dataset, self.category, self.raw_pid, self.path)):
            raise ValueError("dataset/category/raw_pid/path must be nonempty")
        path = PurePosixPath(self.path)
        if path.is_absolute() or ".." in path.parts or "\\" in self.path or ":" in self.path:
            raise ValueError(f"Expected a portable, root-relative path: {self.path}")
        if self.modality not in {"RGB", "NIR", "TIR"}:
            raise ValueError(f"Unknown modality: {self.modality}")
        if self.bbox is not None:
            box = tuple(float(v) for v in self.bbox)
            if len(box) != 4 or not all(math.isfinite(v) for v in box) or box[2] <= 0 or box[3] <= 0:
                raise ValueError(f"Invalid xywh bbox: {box}")
            object.__setattr__(self, "bbox", box)
        if not self.sample_id:
            object.__setattr__(self, "sample_id", f"{self.dataset}:{self.modality}:{self.path}:{self.bbox}")

    @property
    def identity_key(self):
        return f"{self.dataset}:{self.category}:{self.raw_pid}"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


@dataclass
class DatasetBundle:
    name: str
    root: str
    records: list[SampleRecord]
    protocol: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    pending: bool = False


@dataclass
class ManifestCollection:
    bundles: list[DatasetBundle]
    identity_to_label: dict[str, int] = field(default_factory=dict)
    category_to_label: dict[str, int] = field(default_factory=dict)
    modality_to_label: dict[str, int] = field(default_factory=dict)
    domain_to_label: dict[str, int] = field(default_factory=dict)

    @property
    def train_records(self):
        return [r for b in self.bundles for r in b.records if r.split == "train"]

    @property
    def dataset_roots(self):
        return {b.name: b.root for b in self.bundles}

    def rebuild_mappings(self):
        records = self.train_records
        for field_name, values in (
            ("identity_to_label", {r.identity_key for r in records}),
            ("category_to_label", {r.category for r in records}),
            ("modality_to_label", {r.modality for r in records}),
            ("domain_to_label", {r.dataset for r in records}),
        ):
            setattr(self, field_name, {value: i for i, value in enumerate(sorted(values))})
        return self


def resolve_image(record, root):
    root = Path(root).resolve()
    path = (root / record.path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Image escapes dataset root: {record.path}")
    return path


_RETRIEVAL_FILTERS = frozenset({
    "self", "same_camera", "same_identity_same_camera", "same_identity_same_scene",
    "self_and_group", "same_identity_time_window",
})


def _valid_record_field(field_name):
    if not isinstance(field_name, str) or not field_name:
        return False
    if field_name.startswith("metadata."):
        return all(field_name.split(".")[1:])
    return field_name in SampleRecord.__dataclass_fields__ and field_name not in {"metadata", "bbox"}


def validate_retrieval_protocol(protocol):
    """Return a validated copy without assigning an unverified official rule.

    Time filtering is explicitly configured with ``time_window_seconds`` and
    ``time_group_fields``. An empty group list means a shared absolute clock;
    relative per-video clocks must name their video/group field. ``time_field``
    defaults to ``timestamp`` and may also be a dotted ``metadata`` field.
    ``time_value_format`` is ``iso8601`` (default) or ``seconds``; frame numbers
    are never converted to seconds. The window boundary is inclusive.
    """
    if not isinstance(protocol, Mapping):
        raise ValueError("Retrieval protocol must be a mapping")
    result = dict(protocol)
    filtering = result.setdefault("filter", "self")
    if not isinstance(filtering, str) or filtering not in _RETRIEVAL_FILTERS:
        raise ValueError(f"Unknown retrieval filter: {filtering!r}")
    if filtering != "same_identity_time_window":
        return result
    window = result.get("time_window_seconds")
    if isinstance(window, bool) or not isinstance(window, Real):
        raise ValueError("time_window_seconds must be an explicit finite nonnegative number")
    try:
        window = float(window)
    except (ValueError, OverflowError) as error:
        raise ValueError("time_window_seconds must be an explicit finite nonnegative number") from error
    if not math.isfinite(window) or window < 0:
        raise ValueError("time_window_seconds must be an explicit finite nonnegative number")
    result["time_window_seconds"] = window
    value_format = result.setdefault("time_value_format", "iso8601")
    if not isinstance(value_format, str) or value_format not in {"iso8601", "seconds"}:
        raise ValueError("time_value_format must be 'iso8601' or 'seconds'; frame rates are not inferred")
    time_field = result.setdefault("time_field", "timestamp")
    if not _valid_record_field(time_field):
        raise ValueError("time_field must name a record field or a dotted metadata field")
    groups = result.get("time_group_fields")
    if not isinstance(groups, (list, tuple)) or any(not _valid_record_field(name) for name in groups):
        raise ValueError("time_group_fields must be an explicit array of record/metadata field names")
    if len(set(groups)) != len(groups):
        raise ValueError("time_group_fields must not contain duplicate fields")
    result["time_group_fields"] = list(groups)
    return result


def _record_field(record, field_name):
    components = field_name.split(".")
    value = getattr(record, components[0], None)
    for component in components[1:]:
        value = value.get(component) if isinstance(value, Mapping) else None
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"Temporal filter requires {field_name!r} on sample {record.sample_id!r}")
    return value


def _temporal_group(record, protocol):
    values = []
    for field_name in protocol["time_group_fields"]:
        value = _record_field(record, field_name)
        if not isinstance(value, (str, int, float, bool)) or (isinstance(value, float) and not math.isfinite(value)):
            raise ValueError(f"Temporal group {field_name!r} must contain a finite scalar value")
        values.append(value)
    return tuple(values)


def _temporal_value(record, protocol):
    value = _record_field(record, protocol["time_field"])
    if protocol["time_value_format"] == "seconds":
        if isinstance(value, bool) or not isinstance(value, (str, Real)):
            raise ValueError(f"Temporal seconds must be numeric on sample {record.sample_id!r}")
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid temporal seconds on sample {record.sample_id!r}: {value!r}") from error
        if not math.isfinite(result):
            raise ValueError(f"Temporal seconds must be finite on sample {record.sample_id!r}")
        return result
    if not isinstance(value, str) or ("T" not in value and " " not in value):
        raise ValueError(f"Temporal ISO value must include a date and time on sample {record.sample_id!r}")
    try:
        result = datetime.fromisoformat(value)
        return result.astimezone(timezone.utc) if result.utcoffset() is not None else result
    except (ValueError, OverflowError) as error:
        raise ValueError(f"Invalid temporal ISO value on sample {record.sample_id!r}: {value!r}") from error


def validate_temporal_records(records, protocol):
    """Preflight *all* query/gallery records before scoring a temporal task.

    Naive timestamps use their explicit common local clock; no machine timezone
    is consulted. Aware timestamps normalize to UTC. Mixing naive and aware ISO
    timestamps is rejected, including when they occur in different identities
    or clock groups. Missing timestamps/groups are errors, never silent keeps.
    """
    protocol = validate_retrieval_protocol(protocol)
    if protocol["filter"] != "same_identity_time_window":
        return
    awareness = None
    for record in records:
        _temporal_group(record, protocol)
        value = _temporal_value(record, protocol)
        if protocol["time_value_format"] == "iso8601":
            aware = value.utcoffset() is not None
            if awareness is not None and aware != awareness:
                raise ValueError("Temporal ISO values cannot mix timezone-aware and timezone-naive timestamps")
            awareness = aware


def validate_camera_records(records, protocol):
    """Camera-wide exclusion requires a real camera on every observation."""
    if protocol.get("filter") != "same_camera":
        return
    for record in records:
        camera = record.camera_id
        if (isinstance(camera, bool) or not isinstance(camera, (str, int)) or
                (isinstance(camera, str) and not camera.strip())):
            raise ValueError(f"same_camera filter requires a camera_id on sample {record.sample_id!r}")


def excluded_match(query, gallery, protocol):
    """Shared query/gallery predicate; temporal tasks also need full preflight."""
    if not isinstance(protocol, Mapping):
        raise ValueError("Retrieval protocol must be a mapping")
    filtering = protocol.get("filter", "self")
    if not isinstance(filtering, str) or filtering not in _RETRIEVAL_FILTERS:
        raise ValueError(f"Unknown retrieval filter: {filtering!r}")
    if filtering == "same_camera":
        validate_camera_records((query, gallery), protocol)
    if filtering == "same_identity_time_window":
        protocol = validate_retrieval_protocol(protocol)
        # Validate the pair even for a self/negative/group-mismatch candidate;
        # the public preflight additionally checks records absent from pairs.
        validate_temporal_records((query, gallery), protocol)
    if query.sample_id == gallery.sample_id:
        return True
    if filtering == "same_camera":
        return query.dataset == gallery.dataset and query.camera_id == gallery.camera_id
    same_identity = query.identity_key == gallery.identity_key
    if filtering == "same_identity_same_camera" and same_identity:
        return (query.camera_id is not None and gallery.camera_id is not None
                and query.camera_id == gallery.camera_id)
    if filtering == "same_identity_same_scene" and same_identity:
        return (query.scene_id is not None and gallery.scene_id is not None
                and query.scene_id == gallery.scene_id)
    if filtering == "self_and_group":
        return query.group_id is not None and query.group_id == gallery.group_id
    if filtering == "same_identity_time_window" and same_identity:
        if _temporal_group(query, protocol) != _temporal_group(gallery, protocol):
            return False
        delta = _temporal_value(query, protocol) - _temporal_value(gallery, protocol)
        seconds = abs(delta.total_seconds()) if hasattr(delta, "total_seconds") else abs(delta)
        return seconds <= protocol["time_window_seconds"]
    return False
