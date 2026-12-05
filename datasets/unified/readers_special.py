"""Read heterogeneous ReID annotations using only the Python standard library.

Readers emit portable records and explicit evaluation protocols.  They never
rename, copy, crop, or modify source images, and do not manufacture cameras or
official query/gallery partitions where the downloaded data provide none.
"""

from collections import Counter
from dataclasses import replace
from pathlib import Path
import csv
import json
import random
import re

from .schema import DatasetBundle, SampleRecord


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
_SPLITS = ("train", "query", "gallery")
_BOAT_NAME = re.compile(r"(?P<pid>\d+)_c(?P<view>\d+)_(?P<version>\d+)_(?P<frame>\d*)")


def _context(spec, expected_name):
    name = str(spec.get("name", expected_name))
    root = Path(spec["root"]).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"{name}: dataset root does not exist: {root}")
    options = dict(spec.get("options") or {})
    selected = options.get("splits", _SPLITS)
    if isinstance(selected, str):
        selected = [selected]
    selected = tuple(dict.fromkeys(selected))
    if not selected or set(selected) - set(_SPLITS):
        raise ValueError(f"Invalid splits: {selected}; expected a nonempty subset of {_SPLITS}")
    return name, root, options, selected


def _json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def _relative_existing(path, root):
    path = path.resolve()
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as error:
        raise ValueError(f"Image path escapes dataset root: {path}") from error
    if not path.is_file():
        raise FileNotFoundError(f"Missing image: {path}")
    return relative


def _protocol(filter_name="self", identity_overlap="disjoint_train_test", **extra):
    protocol = {
        "type": "custom",
        "filter": filter_name,
        "identity_overlap": identity_overlap,
        "tasks": [{
            "name": "RGB_to_RGB",
            "query_modalities": ["RGB"],
            "gallery_modalities": ["RGB"],
        }],
    }
    protocol.update(extra)
    return protocol


def _valid_queries(records, exclude_group=False):
    """Keep queries with another legal observation of the same identity."""
    identity_counts = Counter(record.identity_key for record in records)
    same_sample = Counter((record.identity_key, record.sample_id) for record in records)
    same_group = Counter(
        (record.identity_key, record.group_id)
        for record in records if record.group_id is not None
    )
    valid = []
    for record in records:
        excluded = same_sample[(record.identity_key, record.sample_id)]
        if exclude_group and record.group_id is not None:
            excluded = same_group[(record.identity_key, record.group_id)]
        if identity_counts[record.identity_key] > excluded:
            valid.append(replace(record, split="query"))
    return valid


def _select(records, selected):
    return [record for record in records if record.split in selected]


def _panda_mapping(root, options):
    explicit = options.get("filename_mapping")
    if explicit:
        mapping_path = Path(explicit).expanduser()
        if not mapping_path.is_absolute():
            mapping_path = root / mapping_path
    else:
        mapping_path = root.parent / "数据集核查" / "iPanda50文件名对应.json"
        if not mapping_path.is_file():
            return {}, None
    entries = _json(mapping_path)
    if not isinstance(entries, list):
        raise ValueError("iPanda filename_mapping must contain a list of explicit mappings")
    mapping = {}
    for entry in entries:
        filename = entry["split_file_name"]
        path = _relative_existing(root / entry["actual_relative_path"], root)
        if filename in mapping and mapping[filename] != path:
            raise ValueError(f"Conflicting iPanda mapping for {filename}")
        mapping[filename] = path
    return mapping, str(mapping_path.resolve())


def _panda_sequence(filename):
    match = re.match(r"^(\d+_v\d+)_f\d+$", Path(filename).stem)
    if match:
        return match.group(1)
    match = re.match(r"^(\d+_\d{8}-\d{6})_", Path(filename).stem)
    return match.group(1) if match else None


def read_ipanda50(spec):
    """Use a single supplied image split with training images as enrollment."""
    name, root, options, selected = _context(spec, "ipanda50")
    split_index = int(options.get("split_index", 0))
    if split_index not in range(5):
        raise ValueError("iPanda split_index must be between 0 and 4")
    image_root = root / "iPanda50-images"
    if not image_root.is_dir():
        raise FileNotFoundError(f"Missing iPanda image directory: {image_root}")
    by_filename = {}
    for path in sorted(image_root.rglob("*")):
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES:
            relative = path.relative_to(root).as_posix()
            if path.name in by_filename:
                raise ValueError(f"Ambiguous iPanda image filename: {path.name}")
            by_filename[path.name] = relative
    mapping, mapping_path = _panda_mapping(root, options)
    records, original_paths = [], {}
    mapped_count = 0
    for source_split in ("train", "test"):
        list_path = root / "iPanda50-split" / f"split{split_index}_{source_split}.txt"
        filenames = [line.strip() for line in list_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if len(filenames) != len(set(filenames)):
            raise ValueError(f"Duplicate entries in {list_path}")
        original_paths[source_split] = set()
        for filename in filenames:
            path = by_filename.get(filename)
            mapping_used = path is None
            if mapping_used:
                path = mapping.get(filename)
                mapped_count += 1
            if path is None:
                raise FileNotFoundError(
                    f"iPanda split entry cannot be resolved: {filename}. "
                    "Chinese filenames are supported; the split entry and disk filename may differ. "
                    f'Generate an explicit mapping with: python repair_ipanda_filenames.py --root "{root}"'
                )
            original_paths[source_split].add(path)
            raw_pid = Path(path).parent.name.split("_", 1)[0]
            if raw_pid != filename.split("_", 1)[0]:
                raise ValueError(f"iPanda identity directory/filename mismatch: {filename}")
            record = SampleRecord(
                dataset=name, category=str(options.get("category", "giant_panda")),
                raw_pid=raw_pid, path=path,
                split="train" if source_split == "train" else "query",
                modality="RGB", group_id=_panda_sequence(filename),
                source_image_id=path, sample_id=f"{name}:{path}",
                metadata={"official_split": source_split, "split_index": split_index,
                          "split_file_name": filename, "filename_mapping_used": mapping_used},
            )
            records.append(record)
            if source_split == "train":
                records.append(replace(record, split="gallery"))
    if original_paths["train"] & original_paths["test"]:
        raise ValueError("iPanda official train/test lists share image paths")
    return DatasetBundle(
        name=name, root=str(root), records=_select(records, selected),
        protocol=_protocol(
            identity_overlap="closed_set", split_index=split_index,
            enrollment="official_train", queries="official_test",
            allow_train_gallery_overlap=True, filename_mapping=mapping_path,
        ),
        notes=[
            "Custom closed-set enrollment protocol: selected official train images are both training data and gallery; official test images are queries.",
            "The official image split shares identities across train/test; this is not an unseen-identity benchmark.",
            "Video/sequence identifiers are retained as groups, but the default evaluation excludes only the query image, not its entire sequence.",
            f"Exactly one official split is used; {mapped_count} entries resolved through the explicit filename mapping; source files were not renamed.",
        ],
    )


def _atrw_rows(root, source_split):
    path = root / f"reid_list_{source_split}.csv"
    rows, seen = [], {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for line_number, row in enumerate(csv.reader(stream), 1):
            if not row or not any(value.strip() for value in row):
                continue
            if len(row) != 2 or not row[0].strip() or not row[1].strip():
                raise ValueError(f"Malformed ATRW identity row at {path}:{line_number}")
            raw_pid, filename = (value.strip() for value in row)
            if filename in seen:
                raise ValueError(f"Duplicate ATRW image entry in {path}: {filename}")
            seen[filename] = raw_pid
            rows.append((raw_pid, filename))
    return rows


def read_atrw(spec):
    """Read labeled entity CSVs; leave official temporal filtering unresolved."""
    name, root, options, selected = _context(spec, "atrw")
    ground_truth = {}
    ground_truth_path = root / "gt_test_plain.json"
    if ground_truth_path.is_file():
        for entry in _json(ground_truth_path):
            filename = f"{int(entry['imgid']):06d}.jpg"
            if filename in ground_truth:
                raise ValueError(f"Duplicate ATRW ground-truth image: {filename}")
            ground_truth[filename] = entry
    records, test_records = [], []
    for source_split in ("train", "test"):
        for raw_pid, filename in _atrw_rows(root, source_split):
            path = _relative_existing(root / source_split / filename, root)
            metadata = {"official_split": source_split, "identity_semantics": "side_specific_entity"}
            entry = ground_truth.get(filename) if source_split == "test" else None
            if entry is not None:
                if str(entry["entityid"]) != raw_pid:
                    raise ValueError(f"ATRW CSV/ground-truth identity mismatch for {filename}")
                metadata.update({"query_mode": entry.get("query"), "frame": entry.get("frame")})
            record = SampleRecord(
                dataset=name, category=str(options.get("category", "amur_tiger")),
                raw_pid=raw_pid, path=path,
                split="train" if source_split == "train" else "gallery",
                modality="RGB", group_id=path, source_image_id=path,
                sample_id=f"{name}:{path}", metadata=metadata,
            )
            records.append(record)
            if source_split == "test":
                test_records.append(record)
    queries = _valid_queries(test_records)
    records.extend(queries)
    return DatasetBundle(
        name=name, root=str(root), records=_select(records, selected),
        protocol=_protocol(
            official_temporal_filter_pending=True,
            queries="labeled_test_with_positive", gallery="labeled_test",
        ),
        notes=[
            "Custom self-excluded RGB retrieval uses the labeled test CSV as gallery and eligible queries; this does not reproduce official ATRW evaluation.",
            "Only CSV-listed images have identity supervision; unlabeled training images and keypoint coordinates are not interpreted as identities.",
            "IDs denote side-specific entities, not necessarily distinct biological tigers. No left/right identities are merged.",
            "Official query mode and frame triples are retained as metadata; camera semantics, frame rate and the official temporal-neighbor filter are not invented.",
            f"Test gallery contains {len(test_records)} downloaded observations; {len(queries)} have a non-self positive.",
        ],
    )


def read_boat(spec):
    """Create a seeded identity split and evaluate only the original 00 images."""
    name, root, options, selected = _context(spec, "boat")
    if str(options.get("test_version", "00")) != "00":
        raise ValueError("boat test_version currently supports only original version '00'")
    fraction = float(options.get("train_fraction", 0.8))
    seed = int(options.get("seed", 1234))
    if not 0 < fraction < 1:
        raise ValueError("boat train_fraction must be strictly between 0 and 1")
    images = sorted(path for path in root.iterdir() if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES)
    parsed = []
    for image in images:
        match = _BOAT_NAME.fullmatch(image.stem)
        if match is None:
            raise ValueError(f"Unexpected boat image filename: {image}")
        fields = match.groupdict()
        if fields["version"] not in {"00", "000", "001", "002", "003", "004", "005"}:
            raise ValueError(f"Unknown boat augmentation version in {image}")
        if not fields["frame"] and fields["version"] != "00":
            raise ValueError(f"Missing boat augmented-frame token in {image}")
        parsed.append((image, fields))
    identities = sorted({fields["pid"] for _, fields in parsed}, key=lambda value: (int(value), value))
    if len(identities) < 2:
        raise ValueError("boat requires at least two identities for a train/test identity split")
    random.Random(seed).shuffle(identities)
    train_count = int(len(identities) * fraction)
    if not 0 < train_count < len(identities):
        raise ValueError("boat train_fraction leaves an empty identity partition")
    training_identities = set(identities[:train_count])
    records, test_records = [], []
    ignored_test_augments = 0
    for image, fields in parsed:
        training = fields["pid"] in training_identities
        original = fields["version"] == "00"
        if not training and not original:
            ignored_test_augments += 1
            continue
        path = _relative_existing(image, root)
        group = (
            f"original/{image.name}" if original else
            f"augmented/{fields['pid']}/c{fields['view']}/{fields['frame']}"
        )
        record = SampleRecord(
            dataset=name, category=str(options.get("category", "boat")),
            raw_pid=fields["pid"], path=path, split="train" if training else "gallery",
            modality="RGB", view_id=int(fields["view"]), group_id=group,
            source_image_id=group, sample_id=f"{name}:{path}",
            metadata={"version": fields["version"], "is_original": original,
                      "camera_or_view_token": f"c{fields['view']}",
                      "frame_token": fields["frame"]},
        )
        records.append(record)
        if not training:
            test_records.append(record)
    queries = _valid_queries(test_records, exclude_group=True)
    records.extend(queries)
    return DatasetBundle(
        name=name, root=str(root), records=_select(records, selected),
        protocol=_protocol(
            "self_and_group", seed=seed, train_fraction=fraction,
            split_unit="identity", test_version="00",
            train_identities=sorted(training_identities, key=int),
            test_identities=sorted(set(identities) - training_identities, key=int),
            training_versions=["00", "000", "001", "002", "003", "004", "005"],
        ),
        notes=[
            "Custom seeded identity split; the downloaded flat directory has no official train/query/gallery lists.",
            "Only version 00 originals are evaluated. All pre-generated versions of training identities remain in training; test-identity augmentations are unused.",
            "Augmented versions 000 through 005 sharing identity/view/final token have the same group; no unverified correspondence to version 00 is assumed.",
            "The complete c-number is preserved as a view marker; physical camera identity is unknown, so camera_id is unset.",
            f"Excluded {ignored_test_augments} test-identity augmented images; gallery={len(test_records)}, eligible queries={len(queries)}.",
        ],
    )


def read_seaturtleid2022(spec):
    """Preserve one metadata split column and use full images by default."""
    name, root, options, selected = _context(spec, "seaturtleid2022")
    split_column = str(options.get("split_column", "split_closed"))
    if split_column not in {"split_closed", "split_closed_random", "split_open"}:
        raise ValueError("Unknown SeaTurtleID2022 split_column")
    input_mode = options.get("input_mode", "full")
    if input_mode != "full":
        raise ValueError("SeaTurtleID2022 currently supports input_mode='full'; body/head crop policies must be specified separately")
    base = root / "turtles-data" / "data"
    csv_path = base / "metadata_splits.csv"
    records, test_records = [], []
    unused_valid = 0
    seen = set()
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "identity", "file_name", split_column}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"Missing SeaTurtle metadata columns: {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            if row["id"] in seen:
                raise ValueError(f"Duplicate SeaTurtle image id: {row['id']}")
            seen.add(row["id"])
            source_split = row[split_column]
            if source_split not in {"train", "valid", "test"}:
                raise ValueError(f"Unknown SeaTurtle split value: {source_split}")
            path = _relative_existing(base / row["file_name"], root)
            if source_split == "valid":
                unused_valid += 1
                continue
            metadata = {
                "official_split": source_split, "split_column": split_column,
                "input_mode": "full", "date": row.get("date"),
                "year": row.get("year"), "clarity": row.get("clarity"),
            }
            record = SampleRecord(
                dataset=name, category=str(options.get("category", "sea_turtle")),
                raw_pid=row["identity"], path=path,
                split="train" if source_split == "train" else "gallery",
                modality="RGB", group_id=f"image/{row['id']}",
                source_image_id=row["id"], timestamp=row.get("timestamp") or None,
                sample_id=f"{name}:image/{row['id']}", metadata=metadata,
            )
            records.append(record)
            if source_split == "test":
                test_records.append(record)
    queries = _valid_queries(test_records)
    records.extend(queries)
    return DatasetBundle(
        name=name, root=str(root), records=_select(records, selected),
        protocol=_protocol(
            identity_overlap="closed_set" if split_column != "split_open" else "partial_train_test",
            split_column=split_column, input_mode="full", valid_policy="unused",
            queries="test_with_nonself_positive", gallery="test_only",
            enrollment="test_only_not_train_plus_valid",
        ),
        notes=[
            "Custom test-within-test retrieval preserves one provided split column; it is not the original open-set or enrollment protocol.",
            "Only the selected train rows are used for training; valid rows remain unused, not folded into training or development validation.",
            "Full original images are read. Annotation category IDs describe body parts, not identities; no body/head crop or segmentation is implied.",
            "Timestamps are preserved; the default filter removes only self, without inventing a time threshold or physical camera labels.",
            f"Unused valid images={unused_valid}; gallery={len(test_records)}; eligible queries={len(queries)}.",
        ],
    )


def read_gzgc(spec):
    """Emit one external evaluation sample per annotated animal bounding box."""
    name, root, options, selected = _context(spec, "gzgc")
    annotation_path = root / "annotations" / "instances_train2020.json"
    annotations = _json(annotation_path)
    categories = {entry["id"]: entry["name"] for entry in annotations["categories"]}
    images = {entry["id"]: entry for entry in annotations["images"]}
    category_selection = options.get("categories")
    if isinstance(category_selection, str):
        category_selection = [category_selection]
    if category_selection is not None:
        unknown = set(category_selection) - set(categories.values())
        if unknown:
            raise ValueError(f"Unknown GZGC categories: {sorted(unknown)}")
    records, seen_ids = [], set()
    for annotation in sorted(annotations["annotations"], key=lambda entry: entry["id"]):
        annotation_id = annotation["id"]
        if annotation_id in seen_ids:
            raise ValueError(f"Duplicate GZGC annotation id: {annotation_id}")
        seen_ids.add(annotation_id)
        category = categories[annotation["category_id"]]
        if category_selection is not None and category not in category_selection:
            continue
        raw_pid = str(annotation["name"]).strip()
        if not raw_pid or raw_pid.lower() in {"unknown", "none", "null"}:
            raise ValueError(f"GZGC annotation {annotation_id} lacks a usable individual name")
        bbox = tuple(float(value) for value in annotation["bbox"])
        if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
            raise ValueError(f"Invalid GZGC bbox for annotation {annotation_id}: {bbox}")
        image = images[annotation["image_id"]]
        path = _relative_existing(root / "images" / "train2020" / image["file_name"], root)
        group = f"image/{image['id']}"
        records.append(SampleRecord(
            dataset=name, category=category, raw_pid=raw_pid, path=path,
            split="gallery", modality="RGB", view_id=annotation.get("viewpoint"),
            group_id=group, source_image_id=str(image["id"]),
            timestamp=image.get("date_captured") or None, bbox=bbox,
            sample_id=f"{name}:annotation/{annotation_id}",
            metadata={"annotation_id": annotation_id, "image_id": image["id"],
                      "category_id": annotation["category_id"],
                      "theta": annotation.get("theta", 0),
                      "viewpoint": annotation.get("viewpoint"),
                      "crop_mode": "axis_aligned_bbox_no_rotation",
                      "source_annotation_split": "train2020"},
        ))
    queries = _valid_queries(records, exclude_group=True)
    all_records = queries + records
    identity_counts = Counter(record.identity_key for record in records)
    return DatasetBundle(
        name=name, root=str(root), records=_select(all_records, selected),
        protocol=_protocol(
            "self_and_group", purpose="external_evaluation_only", split_unit="annotation",
            crop_mode="axis_aligned_bbox_no_rotation", singleton_policy="gallery_only",
            queries="annotations_with_positive_in_another_source_image", gallery="all_annotations",
        ),
        notes=[
            "Custom external evaluation uses the annotations supplied in train2020; downloaded val/test annotations are empty and do not define a ReID test protocol.",
            "Each annotation is one bbox sample with identity (species, individual name); the same photograph may contain several individuals.",
            "Axis-aligned bbox coordinates are retained for loader-time cropping; theta is retained as metadata and no rotation correction is applied.",
            "Gallery includes singleton identities; query eligibility requires a same-identity positive from a different source image. Same-source-image annotations are excluded during ranking.",
            "Species remain separate categories and should also be reported separately. No physical camera labels or biological identities are inferred from individual_ids.",
            f"Gallery annotations={len(records)}; eligible query annotations={len(queries)}; singleton identities={sum(count == 1 for count in identity_counts.values())}.",
        ],
    )
