"""Official MSMT17 V2 query/gallery lists, reserved for external evaluation."""

from pathlib import PurePosixPath
import re

from .readers_standard import _context, _parse, _protocol, _selection
from .schema import DatasetBundle, SampleRecord


_NAME = re.compile(
    r"(?P<pid>\d+)_(?P<index>\d+)_(?P<camera>\d+)_"
    r"(?P<session>[^_]+)_(?P<suffix>\d+_\d+(?:_ex)?)"
)

# Explicit exceptions confirmed in the supplied archive and approved for
# exclusion. Other missing images still fail the normal manifest audit.
_KNOWN_CORRUPT_IMAGES = frozenset({
    "mask_train_v2/1029/1029_018_13_0114afternoon_0972_0.jpg",
    "mask_test_v2/2590/2590_006_07_0114noon_0223_2.jpg",
    "mask_test_v2/2592/2592_003_07_0114noon_0229_0_ex.jpg",
})


def read_msmt17(spec):
    """Use list labels and the filename's third field, without reading train/val.

    Image existence is checked by the normal manifest audit. This lets the
    explicit check_files=False diagnostic mode inspect an incomplete download.
    Only the exact, documented known-corrupt paths are excluded, independently
    of whether an unusable file was left behind during extraction.
    """
    name, root, options = _context(spec, "msmt17")
    _selection(options, "modalities", ("RGB",))
    splits = _selection(options, "splits", ("query", "gallery"))
    test_directory = root / "mask_test_v2"
    if not test_directory.is_dir():
        raise FileNotFoundError(f"Missing MSMT17 V2 test directory: {test_directory}")
    records, seen, skipped, listed_counts = [], {}, [], {}
    for split in splits:
        list_path = root / f"list_{split}.txt"
        rows = list_path.read_text(encoding="utf-8-sig").splitlines()
        count = 0
        listed_counts[split] = 0
        for line_number, line in enumerate(rows, 1):
            if not line.strip():
                continue
            columns = line.split()
            context = f"{list_path}:{line_number}"
            if len(columns) != 2 or not re.fullmatch(r"[0-9]+", columns[1]):
                raise ValueError(f"Invalid MSMT17 path/identity row at {context}: {line!r}")
            relative, label = columns
            relative_path = PurePosixPath(relative)
            if (relative_path.is_absolute() or ".." in relative_path.parts or
                    "\\" in relative or ":" in relative or len(relative_path.parts) != 2 or
                    relative_path.as_posix() != relative):
                raise ValueError(f"Unsafe or unexpected MSMT17 relative image path at {context}: {relative!r}")
            if relative_path.suffix.lower() != ".jpg":
                raise ValueError(f"Expected an MSMT17 JPEG at {context}: {relative!r}")
            fields = _parse(_NAME, relative_path)
            pid = str(int(label))
            if (not re.fullmatch(r"[0-9]+", relative_path.parent.name) or
                    int(relative_path.parent.name) != int(pid) or int(fields["pid"]) != int(pid)):
                raise ValueError(f"MSMT17 list/directory/filename identity mismatch at {context}: {relative!r}")
            camera = int(fields["camera"])
            if not 1 <= camera <= 15:
                raise ValueError(f"MSMT17 camera must be in [1, 15] at {context}: {relative!r}")
            if relative in seen:
                raise ValueError(f"Duplicate MSMT17 image across official lists: {relative!r} ({seen[relative]}, {split})")
            seen[relative] = split
            path = f"mask_test_v2/{relative}"
            listed_counts[split] += 1
            if path in _KNOWN_CORRUPT_IMAGES:
                skipped.append({"path": path, "split": split,
                                "reason": "Known CRC-corrupt image; explicitly excluded by user"})
                continue
            records.append(SampleRecord(
                dataset=name, category="person", raw_pid=pid,
                path=path, split=split, modality="RGB", camera_id=camera,
                group_id=path, source_image_id=path, sample_id=f"{name}:{path}",
                metadata={"split_list": list_path.name, "filename_pid": fields["pid"],
                          "image_index": int(fields["index"]), "session_label": fields["session"],
                          "filename_suffix": fields["suffix"], "extra_suffix": fields["suffix"].endswith("_ex")},
            ))
            count += 1
        if not count:
            raise ValueError(f"Empty MSMT17 split after known-corrupt exclusions: {list_path}")
    protocol = _protocol("same_identity_same_camera", ("RGB",),
                         target_only=True, dataset_version="MSMT17_V2",
                         protocol_name="msmt17_v2_official_rgb",
                         known_corrupt_images=sorted(_KNOWN_CORRUPT_IMAGES),
                         excluded_images=skipped, official_list_counts=listed_counts)
    if skipped:
        protocol.update(type="custom", protocol_name="msmt17_v2_rgb_excluding_known_corrupt")
    return DatasetBundle(
        name=name, root=str(root), records=records,
        protocol=protocol,
        notes=[
            "External evaluation only: list_query/list_gallery select mask_test_v2 images; train/val are never read.",
            "Identity comes from the list label, checked against the identity directory and filename.",
            "Camera is the third underscore-separated filename field; original camera IDs 1..15 are preserved.",
            "Official list order and _ex names are retained except for exact known-corrupt paths; all other missing files remain errors.",
            f"Explicitly excluded {len(skipped)} known-corrupt query/gallery images; paths and reasons are saved in the protocol.",
            "Exclude same-identity, same-camera gallery images; session/suffix fields are metadata, not inferred timestamps.",
        ],
    )
