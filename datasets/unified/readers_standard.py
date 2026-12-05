"""Read standard ReID layouts without importing the training stack.

One record is one observed modality.  Relative POSIX paths keep manifests
portable, while sample IDs identify the same image across query/gallery copies.
No image is decoded, copied, cropped, or modified by these readers.
"""

from pathlib import Path
import re

from .schema import DatasetBundle, SampleRecord


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
_MODALITIES = ("RGB", "NIR", "TIR")
_RGBNT201_NAME = re.compile(r"(?P<pid>\d+)_cam(?P<camera>\d+)_.+")
_RGBNT100_NAME = re.compile(r"(?P<pid>\d+)_c(?P<camera>\d+)_.+")
_MSVR_NAME = re.compile(r"(?P<pid>\d+)_s(?P<scene>\d+)_v(?P<view>\d+)_.+")
_VERI_NAME = re.compile(r"(?P<pid>\d+)_c(?P<camera>\d+)_.+")
_MARKET_NAME = re.compile(
    r"(?P<pid>-?\d+)_c(?P<camera>\d+)s(?P<sequence>\d+)_.+"
)


def _context(spec, expected_name):
    name = str(spec.get("name", expected_name))
    root = Path(spec["root"]).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"{name}: dataset root does not exist: {root}")
    options = dict(spec.get("options") or {})
    return name, root, options


def _selection(options, key, defaults):
    value = options.get(key, defaults)
    if isinstance(value, str):
        value = [value]
    selected = tuple(dict.fromkeys(value))
    invalid = set(selected) - set(defaults)
    if invalid:
        raise ValueError(f"Unsupported {key}: {sorted(invalid)}; expected {defaults}")
    if not selected:
        raise ValueError(f"{key} must not be empty")
    return selected


def _images(directory):
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {directory}")
    images = sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES),
        key=lambda p: p.name,
    )
    if not images:
        raise ValueError(f"No image files found in {directory}")
    return images


def _parse(pattern, path):
    match = pattern.fullmatch(path.stem)
    if match is None:
        raise ValueError(f"Unexpected image filename: {path}")
    return match.groupdict()


def _relative(path, root):
    return path.relative_to(root).as_posix()


def _paired_files(base, modality_dirs, modalities):
    """Reject missing observations instead of manufacturing modality pairs."""
    by_modality = {
        modality: {p.name: p for p in _images(base / modality_dirs[modality])}
        for modality in modalities
    }
    reference = set(by_modality[modalities[0]])
    for modality, files in by_modality.items():
        if set(files) != reference:
            missing = sorted(reference - set(files))[:3]
            extra = sorted(set(files) - reference)[:3]
            raise ValueError(
                f"Unpaired {modality} observations in {base}: missing={missing}, extra={extra}"
            )
    return by_modality


def _protocol(filter_name, modalities, **extra):
    protocol = {
        "filter": filter_name,
        "identity_overlap": "disjoint_train_test",
        "tasks": [
            {
                "name": f"{modality}_to_{modality}",
                "query_modalities": [modality],
                "gallery_modalities": [modality],
            }
            for modality in modalities
        ],
    }
    protocol.update(extra)
    return protocol


def read_rgbnt201(spec):
    """Use one training subset; the test observations serve as query/gallery."""
    name, root, options = _context(spec, "rgbnt201")
    modalities = _selection(options, "modalities", _MODALITIES)
    splits = _selection(options, "splits", ("train", "query", "gallery"))
    train_directory = options.get("train_directory", "train_171")
    if train_directory not in {"train_171", "train_141"}:
        raise ValueError("RGBNT201 train_directory must be train_171 or train_141")
    directories = {"train": train_directory, "query": "test", "gallery": "test"}
    modality_dirs = {"RGB": "RGB", "NIR": "NI", "TIR": "TI"}
    cache = {}
    records = []
    for split in splits:
        directory = directories[split]
        if directory not in cache:
            cache[directory] = _paired_files(root / directory, modality_dirs, modalities)
        files = cache[directory]
        for filename in sorted(files[modalities[0]]):
            fields = _parse(_RGBNT201_NAME, files[modalities[0]][filename])
            group_id = f"{directory}/{filename}"
            for modality in modalities:
                path = _relative(files[modality][filename], root)
                records.append(SampleRecord(
                    dataset=name, category="person", raw_pid=fields["pid"],
                    path=path, split=split, modality=modality,
                    camera_id=int(fields["camera"]), group_id=group_id,
                    source_image_id=path, sample_id=f"{name}:{path}",
                ))
    return DatasetBundle(
        name=name, root=str(root), records=records,
        protocol=_protocol("same_identity_same_camera", modalities),
        notes=[
            f"Only {train_directory} is selected for training; train_141 and train_171 are not combined.",
            "Query and gallery share the test images; exclude same-identity, same-camera items, including self.",
            "Each RGB/NI/TI filename is one observed triplet, emitted as RGB/NIR/TIR records.",
        ],
    )


def read_rgbnt100(spec):
    """Map the official concatenated-image split lists back to R/N/T originals."""
    name, root, options = _context(spec, "rgbnt100")
    image_source = options.get("image_source", "original")
    if image_source != "original":
        raise ValueError(
            "RGBNT100 currently supports image_source='original' only; concatenated images require explicit cropping"
        )
    modalities = _selection(options, "modalities", _MODALITIES)
    splits = _selection(options, "splits", ("train", "query", "gallery"))
    directories = {
        "train": "bounding_box_train", "query": "query", "gallery": "bounding_box_test"
    }
    modality_dirs = {"RGB": "R", "NIR": "N", "TIR": "T"}
    records = []
    for split in splits:
        for reference in _images(root / "rgbir" / directories[split]):
            fields = _parse(_RGBNT100_NAME, reference)
            group_id = f"{fields['pid']}/{reference.name}"
            for modality in modalities:
                original = root / modality_dirs[modality] / fields["pid"] / reference.name
                if not original.is_file():
                    raise FileNotFoundError(f"Missing {modality} original for {reference}: {original}")
                path = _relative(original, root)
                records.append(SampleRecord(
                    dataset=name, category="vehicle", raw_pid=fields["pid"],
                    path=path, split=split, modality=modality,
                    camera_id=int(fields["camera"]), group_id=group_id,
                    source_image_id=path, sample_id=f"{name}:{path}",
                    metadata={"split_reference": _relative(reference, root), "image_source": "original"},
                ))
    return DatasetBundle(
        name=name, root=str(root), records=records,
        protocol=_protocol("same_identity_same_camera", modalities, image_source="original"),
        notes=[
            "Official split membership comes from rgbir filenames; images are read from R/N/T originals.",
            "Original R/N/T image dimensions/preprocessing differ from the processed concatenated rgbir images.",
            "The concatenated images and originals are alternative representations, not additional observations.",
        ],
    )


def read_msvr310(spec):
    """Preserve the scene exclusion rule and the distinct view field."""
    name, root, options = _context(spec, "msvr310")
    modalities = _selection(options, "modalities", _MODALITIES)
    splits = _selection(options, "splits", ("train", "query", "gallery"))
    directories = {
        "train": "bounding_box_train", "query": "query3", "gallery": "bounding_box_test"
    }
    modality_dirs = {"RGB": "vis", "NIR": "ni", "TIR": "th"}
    records = []
    for split in splits:
        split_root = root / directories[split]
        if not split_root.is_dir():
            raise FileNotFoundError(f"Missing dataset directory: {split_root}")
        identity_dirs = sorted(p for p in split_root.iterdir() if p.is_dir() and not p.name.startswith("."))
        if not identity_dirs:
            raise ValueError(f"No identity directories found in {split_root}")
        for identity_dir in identity_dirs:
            files = _paired_files(identity_dir, modality_dirs, modalities)
            for filename in sorted(files[modalities[0]]):
                fields = _parse(_MSVR_NAME, files[modalities[0]][filename])
                if fields["pid"] != identity_dir.name:
                    raise ValueError(f"Identity directory/filename mismatch: {identity_dir / filename}")
                group_id = f"{fields['pid']}/{filename}"
                for modality in modalities:
                    path = _relative(files[modality][filename], root)
                    source_id = f"{fields['pid']}/{modality_dirs[modality]}/{filename}"
                    records.append(SampleRecord(
                        dataset=name, category="vehicle", raw_pid=fields["pid"],
                        path=path, split=split, modality=modality,
                        scene_id=int(fields["scene"]), view_id=int(fields["view"]),
                        group_id=group_id, source_image_id=source_id,
                        sample_id=f"{name}:{source_id}",
                    ))
    return DatasetBundle(
        name=name, root=str(root), records=records,
        protocol=_protocol("same_identity_same_scene", modalities),
        notes=[
            "Only bounding_box_train/query3/bounding_box_test are read; alternative train/test/query copies are excluded.",
            "Scene IDs govern evaluation exclusions; view IDs are retained separately and are not scene IDs.",
            "Query/gallery copies of the same observation have the same sample_id.",
        ],
    )


def read_veri(spec):
    name, root, options = _context(spec, "veri")
    modalities = _selection(options, "modalities", ("RGB",))
    splits = _selection(options, "splits", ("train", "query", "gallery"))
    directories = {"train": "image_train", "query": "image_query", "gallery": "image_test"}
    records = []
    for split in splits:
        for image in _images(root / directories[split]):
            fields = _parse(_VERI_NAME, image)
            records.append(SampleRecord(
                dataset=name, category="vehicle", raw_pid=fields["pid"],
                path=_relative(image, root), split=split, modality="RGB",
                camera_id=int(fields["camera"]), group_id=image.name,
                source_image_id=image.name, sample_id=f"{name}:{image.name}",
            ))
    return DatasetBundle(
        name=name, root=str(root), records=records,
        protocol=_protocol("same_identity_same_camera", modalities),
        notes=[
            "Vehicle identity and camera come from the filename; color/type metadata are not identity labels.",
            "Only image_train/image_query/image_test are scanned; auxiliary maps and annotations are excluded.",
        ],
    )


def read_market1501(spec):
    """Target-only reader: never expose Market training or gt_bbox images."""
    name, root, options = _context(spec, "market1501")
    modalities = _selection(options, "modalities", ("RGB",))
    splits = _selection(options, "splits", ("query", "gallery"))
    directories = {"query": "query", "gallery": "bounding_box_test"}
    records = []
    junk_count = 0
    distractor_count = 0
    for split in splits:
        for image in _images(root / directories[split]):
            fields = _parse(_MARKET_NAME, image)
            raw_pid = fields["pid"]
            if raw_pid == "-1":
                junk_count += 1
                continue
            distractor = int(raw_pid) == 0
            if distractor:
                distractor_count += 1
                # Label 0000 denotes unrelated detections, not one shared identity.
                raw_pid = f"{raw_pid}:{image.name}"
            records.append(SampleRecord(
                dataset=name, category="person", raw_pid=raw_pid,
                path=_relative(image, root), split=split, modality="RGB",
                camera_id=int(fields["camera"]), group_id=image.name,
                source_image_id=image.name, sample_id=f"{name}:{image.name}",
                metadata={"distractor": distractor, "sequence_id": int(fields["sequence"])},
            ))
    return DatasetBundle(
        name=name, root=str(root), records=records,
        protocol=_protocol(
            "same_identity_same_camera", modalities,
            target_only=True, ignore_junk_pid="-1", distractor_pid="0000",
        ),
        notes=[
            "Target-only source: bounding_box_train and gt_bbox are never read.",
            f"Skipped {junk_count} junk (-1) observations and retained {distractor_count} distractors with unique keys.",
            "Market is an unseen dataset/domain when source training already contains people, not an unseen object category.",
        ],
    )
