"""WHU-MARS source training and single-image multispectral retrieval."""

import re

from .readers_standard import _context, _images, _parse, _protocol, _relative, _selection
from .schema import DatasetBundle, SampleRecord


_MODALITY_DIRS = {"RGB": ("RGB", 1), "NIR": ("IR", 2), "TIR": ("Thermal", 3)}
_NAME = re.compile(r"(?P<pid>\d+)_c(?P<camera>\d+)_m(?P<modality>\d+)_f(?P<frame>\d+)")


def _observations(directory, modality, modality_number):
    observations = {}
    for image in _images(directory):
        fields = _parse(_NAME, image)
        camera, frame = int(fields["camera"]), int(fields["frame"])
        if int(fields["modality"]) != modality_number:
            raise ValueError(f"WHU-MARS modality directory/filename mismatch: {image}")
        if camera < 1:
            raise ValueError(f"WHU-MARS camera ID must be positive: {image}")
        key = (fields["pid"], camera, frame)
        if key in observations:
            raise ValueError(f"Duplicate WHU-MARS {modality} observation: {image}")
        observations[key] = image
    return observations


def read_whu_mars(spec):
    """Use train/query/test, keeping spectra as separate real observations.

    query is intentionally not paired across modalities: its per-modality
    frames differ. querymm is an explicit alternative, never an extra split.
    Query/gallery copies retain the same observation ID but their own paths.
    """
    name, root, options = _context(spec, "whu_mars")
    modalities = _selection(options, "modalities", tuple(_MODALITY_DIRS))
    splits = _selection(options, "splits", ("train", "query", "gallery"))
    if ("query" in splits) != ("gallery" in splits):
        raise ValueError("WHU-MARS query and gallery must be selected together")
    query_directory = options.get("query_directory", "query")
    if query_directory not in {"query", "querymm"}:
        raise ValueError("WHU-MARS query_directory must be query or querymm")
    retrieval = "query" in splits
    cache = {}

    def scan(directory, paired):
        by_modality = {
            modality: _observations(root / directory / _MODALITY_DIRS[modality][0],
                                    modality, _MODALITY_DIRS[modality][1])
            for modality in modalities
        }
        reference = set(by_modality[modalities[0]])
        if paired:
            for modality, observations in by_modality.items():
                keys = set(observations)
                if keys != reference:
                    raise ValueError(
                        f"Unpaired WHU-MARS {modality} observations in {directory}: "
                        f"missing={sorted(reference - keys)[:3]}, extra={sorted(keys - reference)[:3]}"
                    )
        cache[directory] = by_modality
        return by_modality

    train_ids = set()
    if "train" in splits:
        train = scan("train", paired=True)
        train_ids = {key[0] for key in train[modalities[0]]}
    test_available = (root / "test").is_dir()
    test_ids = set()
    if test_available or retrieval:
        gallery = scan("test", paired=True)
        test_ids = {key[0] for key in gallery[modalities[0]]}
    shared = train_ids & test_ids
    if shared:
        raise ValueError(f"WHU-MARS training/test identity overlap: {sorted(shared)[:5]}")
    if retrieval:
        query = scan(query_directory, paired=(query_directory == "querymm"))
        for modality in modalities:
            missing = set(query[modality]) - set(gallery[modality])
            if missing:
                raise ValueError(f"WHU-MARS {modality} query observations absent from test gallery: {sorted(missing)[:3]}")

    records = []
    directories = {"train": "train", "query": query_directory, "gallery": "test"}
    for split in splits:
        observations = cache[directories[split]]
        keys = sorted({key for files in observations.values() for key in files})
        for pid, camera, frame in keys:
            group_id = f"{pid}:c{camera}:f{frame}"
            for modality in modalities:
                image = observations[modality].get((pid, camera, frame))
                if image is None:
                    continue  # query modalities legitimately select different frames.
                source_id = f"{modality}:{group_id}"
                records.append(SampleRecord(
                    dataset=name, category="person", raw_pid=pid,
                    path=_relative(image, root), split=split, modality=modality,
                    camera_id=camera, group_id=group_id, source_image_id=source_id,
                    sample_id=f"{name}:{source_id}",
                    metadata={"frame_id": frame, "original_modality_id": _MODALITY_DIRS[modality][1]},
                ))
    protocol = _protocol("same_camera", modalities,
        protocol_name=f"whu_mars_{query_directory}_camera_exclusion", input_mode="single_image",
        training_only=not retrieval, query_directory=query_directory, gallery_directory="test",
        paired_training_modalities=list(modalities),
        heldout_identity_check={"directory": "test", "checked": test_available, "identities": len(test_ids)})
    if retrieval:
        protocol["tasks"].append({"name": "ALL_to_ALL", "query_modalities": list(modalities),
                                  "gallery_modalities": list(modalities)})
    else:
        protocol["tasks"] = []
    return DatasetBundle(
        name=name, root=str(root), records=records,
        protocol=protocol,
        notes=[
            "Only train/{RGB,IR,Thermal} supplies training observations; query/querymm/test are held out.",
            "RGB/IR/Thermal map to RGB/NIR/TIR; identity, camera and frame pair spectra, not the full filename.",
            "Each spectrum is a separate observation; paired spectra share a capture group, not a source image.",
            "Frame numbers are preserved as metadata, not interpreted as timestamps.",
            f"Query selection is {query_directory}; query and querymm are alternatives, not combined observations.",
            "Retrieval excludes every same-camera gallery observation, regardless of identity or modality.",
            "ALL_to_ALL uses single-image queries and a mixed-modality gallery; it does not fuse three input images.",
        ],
    )
