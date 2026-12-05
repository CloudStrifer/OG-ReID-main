"""Compare cross-camera retrieval on seen and unseen RGBNT201 identities under matched draws."""

import argparse
from collections import defaultdict
import random

import torch
import torch.nn.functional as F

from datasets.unified import load_collection
from train_baseline import make_image_transform
from utils.evaluation import _FeatureCache, load_evaluation_model


MODES = ("RGB", "NIR", "TIR")
TASKS = (("RGB", "RGB"), ("TIR", "TIR"), ("NIR", "TIR"), ("TIR", "NIR"),
         ("RGB", "TIR"), ("TIR", "RGB"))
COHORT_SIZE = 30
DRAWS = 100


def paired_records(records, split):
    captures = defaultdict(dict)
    for r in records:
        if r.split == split and r.camera_id in (1, 2) and r.modality in MODES:
            capture = captures[r.identity_key, r.camera_id, r.group_id]
            if not r.group_id or r.modality in capture:
                raise ValueError(f"Missing or ambiguous capture group for {r.path}")
            capture[r.modality] = r
    views = defaultdict(lambda: defaultdict(list))
    for (pid, camera, group), capture in sorted(captures.items()):
        if set(capture) != set(MODES):
            raise ValueError(f"Incomplete RGB/NIR/TIR capture: {group}")
        views[pid][camera].append(capture)
    # Each capture occupies the same row in all three feature matrices.
    ordered = {mode: [] for mode in MODES}
    pools = {}
    for pid, cameras in views.items():
        if set(cameras) != {1, 2}:
            continue
        pools[pid] = {}
        for camera, groups in cameras.items():
            start = len(ordered["RGB"])
            pools[pid][camera] = range(start, start + len(groups))
            for mode in MODES:
                ordered[mode].extend(group[mode] for group in groups)
    if len(pools) < COHORT_SIZE:
        raise ValueError(f"{split}: need {COHORT_SIZE} identities shared by cam1 and cam2, got {len(pools)}")
    return ordered, pools


def matched_rank1(features, pools):
    rng = random.Random(1234)
    identities = sorted(pools)
    targets = torch.arange(COHORT_SIZE)
    hits = dict.fromkeys(TASKS, 0)
    for _ in range(DRAWS):
        cohort = rng.sample(identities, COHORT_SIZE)
        indices = {cam: [rng.choice(pools[pid][cam]) for pid in cohort] for cam in (1, 2)}
        for qcam, gcam in ((1, 2), (2, 1)):
            queries = {mode: matrix[indices[qcam]] for mode, matrix in features.items()}
            gallery = {mode: matrix[indices[gcam]].T for mode, matrix in features.items()}
            for qmode, gmode in TASKS:
                scores = queries[qmode] @ gallery[gmode]
                hits[qmode, gmode] += int((scores.argmax(dim=1) == targets).sum())
    return {key: 100 * value / (DRAWS * 2 * COHORT_SIZE) for key, value in hits.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="logs/source9_rgbnt201_cross_camera_25/checkpoint_last.pth")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--manifests")
    parser.add_argument("--data-root")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.backends.mkldnn.enabled = False
    model, config, mappings, info = load_evaluation_model(args.checkpoint, device)
    collection = load_collection(args.manifests or config["manifests"], data_root=args.data_root or config["data_root"])
    bundle = next(b for b in collection.bundles if b.name == "rgbnt201")
    cache = _FeatureCache(model, collection, mappings, device, make_image_transform(config, train=False),
                          config["train"]["batch_size"], 0)
    print(f"epoch={info['epoch']} sha256={info['sha256']} draws={DRAWS} gallery_ids={COHORT_SIZE}", flush=True)
    results = {}
    for split in ("train", "query"):
        ordered, pools = paired_records(bundle.records, split)
        if any((pid in mappings["identity_to_label"]) != (split == "train") for pid in pools):
            raise ValueError(f"{split}: manifest identities disagree with checkpoint training identities")
        print(f"{split}: {len(pools)} eligible identities, {len(ordered['RGB'])} captures", flush=True)
        features = {mode: F.normalize(cache.get(ordered[mode]), dim=1) for mode in MODES}
        results[split] = matched_rank1(features, pools)
    print("task           seen_R1    unseen_R1")
    for key in TASKS:
        print(f"{'_to_'.join(key):12} {results['train'][key]:8.2f}% {results['query'][key]:10.2f}%")


if __name__ == "__main__":
    main()
