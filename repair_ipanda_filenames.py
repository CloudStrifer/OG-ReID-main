"""Generate an explicit iPanda filename mapping without renaming any images.

Only a unique identity/timestamp/final-number match is accepted. Ambiguous,
missing, cross-identity or many-to-one matches fail before writing output.
The result is consumed by the existing unified iPanda reader.
"""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import tempfile


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
_TIMESTAMP_NAME = re.compile(
    r"(?P<pid>[0-9]+)_(?P<timestamp>[0-9]{8}-[0-9]{6})_.+_(?P<number>[0-9]+)"
)


def _key(filename):
    path = Path(filename)
    match = _TIMESTAMP_NAME.fullmatch(path.stem)
    if match is None:
        return None
    return match["pid"], match["timestamp"], match["number"], path.suffix.lower()


def build_mapping(root, *, split_index=0, existing_entries=None):
    root = Path(root).expanduser().resolve()
    if split_index not in range(5):
        raise ValueError("split_index must be between 0 and 4")
    image_root = (root / "iPanda50-images").resolve()
    if not image_root.is_dir():
        raise FileNotFoundError(f"Missing iPanda image directory: {image_root}")
    by_filename, by_key = {}, defaultdict(list)
    for image in sorted(image_root.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in _IMAGE_SUFFIXES:
            continue
        if image.name in by_filename:
            raise ValueError(f"Ambiguous iPanda image filename: {image.name}")
        by_filename[image.name] = image
        key = _key(image.name)
        if key is not None and image.parent.name.split("_", 1)[0] == key[0]:
            by_key[key].append(image)

    existing = {}
    if existing_entries is not None:
        if not isinstance(existing_entries, list):
            raise ValueError("Existing filename mapping must be a list")
        for entry in existing_entries:
            if not isinstance(entry, dict) or not all(isinstance(entry.get(key), str) for key in
                    ("split_file_name", "actual_relative_path")):
                raise ValueError("Existing mappings require split_file_name and actual_relative_path strings")
            name = entry["split_file_name"]
            if name in existing and existing[name]["actual_relative_path"] != entry["actual_relative_path"]:
                raise ValueError(f"Conflicting existing filename mapping: {name}")
            existing[name] = entry

    requested, split_sizes, names_by_split = [], {}, {}
    for split in ("train", "test"):
        path = root / "iPanda50-split" / f"split{split_index}_{split}.txt"
        names = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if not names or len(names) != len(set(names)):
            raise ValueError(f"Empty or duplicate iPanda split entries: {path}")
        if any("/" in name or "\\" in name for name in names):
            raise ValueError(f"iPanda split entries must be bare filenames: {path}")
        split_sizes[split] = len(names)
        names_by_split[split] = set(names)
        requested.extend(names)
    if names_by_split["train"] & names_by_split["test"]:
        raise ValueError("iPanda train/test lists share filenames")

    mappings, claimed, problems = [], {}, []
    exact_count = 0
    for filename in requested:
        actual = by_filename.get(filename)
        method = "exact"
        old = existing.get(filename)
        if actual is None and old is not None:
            candidate = (root / old["actual_relative_path"]).resolve()
            if not candidate.is_relative_to(image_root):
                problems.append(f"{filename!r}: existing mapping points outside images: {candidate}")
                continue
            if candidate.is_file():
                actual, method = candidate, "existing_mapping"
        if actual is None:
            key = _key(filename)
            candidates = by_key.get(key, []) if key is not None else []
            if len(candidates) != 1:
                candidate_names = [p.relative_to(root).as_posix() for p in candidates]
                problems.append(f"{filename!r}: {len(candidates)} candidates {candidate_names!r}")
                continue
            actual, method = candidates[0], "unique_identity_timestamp_number"
        actual = actual.resolve()
        if not actual.is_relative_to(image_root) or not actual.is_file():
            problems.append(f"{filename!r}: mapping points outside images or to a missing image: {actual}")
            continue
        pid = filename.split("_", 1)[0]
        if actual.parent.name.split("_", 1)[0] != pid:
            problems.append(f"{filename!r}: mapping changes identity: {actual}")
            continue
        relative = actual.relative_to(root).as_posix()
        if relative in claimed and claimed[relative] != filename:
            problems.append(f"{filename!r} and {claimed[relative]!r} resolve to the same image: {relative}")
            continue
        claimed[relative] = filename
        if method == "exact":
            exact_count += 1
            continue
        entry = dict(old) if old is not None else {}
        entry.update(split_file_name=filename, actual_relative_path=relative, match_method=method)
        if _key(filename) is not None:
            entry["identity_timestamp_number_extension"] = list(_key(filename))
        mappings.append(entry)
    if problems:
        raise ValueError("Cannot safely resolve iPanda filenames; no mapping was written:\n" + "\n".join(problems))
    return sorted(mappings, key=lambda entry: entry["split_file_name"]), {
        "split_index": split_index, "split_sizes": split_sizes,
        "exact_matches": exact_count, "mapped_entries": len(mappings), "resolved_images": len(claimed),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Directory containing iPanda50-images and iPanda50-split")
    parser.add_argument("--split-index", type=int, choices=range(5), default=0)
    parser.add_argument("--output", help="Defaults to the unified reader's standard mapping location")
    args = parser.parse_args(argv)
    root = Path(args.root).expanduser().resolve()
    output = Path(args.output).expanduser().resolve() if args.output else (
        root.parent / "数据集核查" / "iPanda50文件名对应.json")
    if output.is_relative_to(root / "iPanda50-images") or output.is_relative_to(root / "iPanda50-split"):
        raise ValueError("Mapping output must be outside original image and split directories")
    entries = json.loads(output.read_text(encoding="utf-8-sig")) if output.is_file() else None
    mappings, summary = build_mapping(root, split_index=args.split_index, existing_entries=entries)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                         prefix=f".{output.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(mappings, ensure_ascii=True, indent=2) + "\n")
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    print(json.dumps({**summary, "mapping_file": str(output)}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
