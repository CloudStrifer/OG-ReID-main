"""Ablation catalog validation and honest scheduled-budget estimates.

Configuration parsing delegates to the real training entry point. Validation
does not instantiate a backbone, download weights, or start an experiment.
"""

from argparse import Namespace
import copy
import json
import math
import operator
from pathlib import Path


DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / "configs" / "experiments.json"
MAIN_EXPERIMENTS = ("global", "parts", "idpel", "idpel_cmsem", "factor_holdout_no_inner", "full_fmeg")
_FLAGS = {
    # local, reliability, Cue weight, memory, factor episodes, inner adaptation
    "global": (False, False, 0.0, False, False, False),
    "parts": (True, False, 0.0, False, False, False),
    "idpel": (True, True, 1.0, False, False, False),
    "idpel_cmsem": (True, True, 1.0, True, False, False),
    "factor_holdout_no_inner": (True, True, 1.0, True, True, False),
    "full_fmeg": (True, True, 1.0, True, True, True),
}
COMMON_FIELDS = (
    "version", "seed", "manifests", "data_root", "model.name", "model.pretrained",
    "model.freeze_backbone", "input", "train", "eval",
)


def load_experiment_catalog(path=DEFAULT_CATALOG):
    """Read catalog JSON; append absolute config_path to each experiment entry."""
    path = Path(path).resolve()
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if catalog.get("version") != 1 or not isinstance(catalog.get("experiments"), list):
        raise ValueError("Experiment catalog requires version=1 and an experiments list.")
    seen = set()
    for item in catalog["experiments"]:
        name = item.get("id")
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("Experiment ids must be nonempty and unique.")
        seen.add(name)
        if item.get("status") not in ("ready", "pending"):
            raise ValueError(f"Invalid declared experiment status for {name}.")
        if not isinstance(item.get("config"), str) or not item["config"]:
            raise ValueError(f"Missing config path for {name}.")
        item["config_path"] = str((path.parent / item["config"]).resolve())
        reasons = item.get("pending_reasons", [])
        if item["status"] == "pending" and (not isinstance(reasons, list) or not reasons or not all(isinstance(reason, str) and reason for reason in reasons)):
            raise ValueError(f"Pending experiment {name} needs explicit reasons.")
    catalog["catalog_path"] = str(path)
    return catalog


def load_experiment_config(path):
    """Use read_config and all three configure functions with no CLI overrides."""
    from train_baseline import read_config, configure_idpel, configure_cmsem, configure_fmeg
    config = read_config(path)
    args = Namespace(**{key: None for key in (
        "idpel_mode", "cue_weight", "cue_warmup_epochs", "cmsem", "memory_weight",
        "memory_warmup_epochs", "memory_momentum", "fmeg", "inner_loop", "inner_lr",
        "meta_weight", "fmeg_warmup_epochs", "fmeg_factors",
    )})
    configure_idpel(config, args)
    configure_cmsem(config, args)
    configure_fmeg(config, args)
    return config


def _get(config, dotted):
    value = config
    for key in dotted.split("."):
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"Missing comparison field {dotted}.")
        value = value[key]
    return value


def _check_flags(name, config, flags):
    fields = ("idpel.enabled", "idpel.reliability_enabled", "idpel.cue_weight",
              "cmsem.enabled", "fmeg.enabled", "fmeg.inner_loop")
    for field, expected in zip(fields, flags):
        actual = _get(config, field)
        if isinstance(expected, bool) and not isinstance(actual, bool):
            raise ValueError(f"{name}: {field} must be boolean.")
        if actual != expected:
            raise ValueError(f"{name}: incorrect ablation switch {field}: {actual!r} != {expected!r}")


def validate_experiment_catalog(path=DEFAULT_CATALOG, *, check_weights=False):
    """Validate shared controls, module switches and the identical episode pair.

    With check_weights=False a missing ready-entry weight is reported as a
    resource check rather than preventing offline matrix validation. Setting it
    true rejects missing ready resources; pending ImageNet entries always remain
    excluded from the runnable set until the catalog is explicitly updated.
    """
    catalog = load_experiment_catalog(path)
    entries = {item["id"]: item for item in catalog["experiments"]}
    required = set(MAIN_EXPERIMENTS) | {"imagenet_global", "imagenet_full_fmeg"}
    if not required.issubset(entries):
        raise ValueError(f"Missing required ablation experiments: {sorted(required - entries.keys())}")
    configs = {name: load_experiment_config(item["config_path"]) for name, item in entries.items()}
    reference = configs["global"]
    fixed = {"seed": 1234, "input.image_size": [224, 224], "input.resize_mode": "resize",
             "input.normalization": "clip", "train.batch_size": 32, "train.num_instances": 4,
             "train.amp": False, "train.num_workers": 0, "train.epochs": 60}
    for field, expected in fixed.items():
        if _get(reference, field) != expected:
            raise ValueError(f"Shared control {field} must be {expected!r}.")
    outputs = set()
    for name in MAIN_EXPERIMENTS:
        item, config = entries[name], configs[name]
        if item["status"] != "ready" or item.get("pretraining") != "clip" or item.get("comparison_group") != "main_clip":
            raise ValueError(f"{name} must be a ready main_clip experiment.")
        if config["model"]["name"] != "clip_vit_b16":
            raise ValueError(f"{name} must use the shared CLIP ViT-B/16 backbone.")
        for field in COMMON_FIELDS:
            if _get(config, field) != _get(reference, field):
                raise ValueError(f"Common setting {field} differs in {name}.")
        _check_flags(name, config, _FLAGS[name])
        if config["output"] in outputs:
            raise ValueError("Ablations must have distinct output directories.")
        outputs.add(config["output"])
        for section, ignored in (("idpel", {"enabled", "reliability_enabled", "cue_weight"}),
                                 ("cmsem", {"enabled"}), ("fmeg", {"enabled", "inner_loop"})):
            actual = {key: value for key, value in config[section].items() if key not in ignored}
            expected = {key: value for key, value in reference[section].items() if key not in ignored}
            if actual != expected:
                raise ValueError(f"Shared {section} hyperparameters differ in {name}.")
    no_inner = copy.deepcopy(configs["factor_holdout_no_inner"])
    full = copy.deepcopy(configs["full_fmeg"])
    no_inner.pop("output")
    full.pop("output")
    no_inner["fmeg"]["inner_loop"] = True
    if no_inner != full:
        raise ValueError("Full/no-inner configurations must differ only in output and inner_loop.")
    for name, counterpart in (("imagenet_global", "global"), ("imagenet_full_fmeg", "full_fmeg")):
        item, config = entries[name], configs[name]
        if item.get("pretraining") != "imagenet" or item.get("comparison_group") != "backbone_pretraining_variants":
            raise ValueError(f"{name} must be a registered ImageNet backbone/pretraining variant.")
        if config["model"]["name"] != "imagenet_vit_b16" or config["input"].get("normalization") != "imagenet":
            raise ValueError(f"{name} requires ImageNet backbone and weight-matched normalization.")
        if Path(config["model"]["pretrained"]).name != "vit_b_16-c867db91.pth":
            raise ValueError(f"{name} must name the declared torchvision IMAGENET1K_V1 checkpoint.")
        comparable = copy.deepcopy(config)
        control = copy.deepcopy(configs[counterpart])
        for value in (comparable, control):
            value.pop("output")
            value["model"].pop("name")
            value["model"].pop("pretrained")
            value["input"].pop("normalization")
        if comparable != control:
            raise ValueError(f"{name} differs from {counterpart} beyond the declared backbone/pretraining variant.")
        if config["output"] in outputs:
            raise ValueError("Ablations must have distinct output directories.")
        outputs.add(config["output"])
    resources = {}
    for name, config in configs.items():
        exists = Path(config["model"]["pretrained"]).is_file()
        resources[name] = {"pretrained_exists": exists, "pretrained": config["model"]["pretrained"]}
        if check_weights and entries[name]["status"] == "ready" and not exists:
            raise FileNotFoundError(f"Ready experiment {name} lacks its local pretrained checkpoint.")
    return dict(valid=True, catalog_path=catalog["catalog_path"], experiment_ids=list(entries),
                ready_experiment_ids=[name for name, item in entries.items() if item["status"] == "ready"],
                pending_experiment_ids=[name for name, item in entries.items() if item["status"] == "pending"],
                common_fields=list(COMMON_FIELDS),
                same_episode_order_pairs=[["factor_holdout_no_inner", "full_fmeg"]],
                resources=resources, warnings=[
                    "Scheduled row counts are not unique-image coverage; ordinary and factor samplers differ.",
                    "Temporary inner adaptation adds gradient computation; equal epochs/rows do not mean equal compute.",
                    "ImageNet comparisons change the compatible backbone implementation as well as pretraining; avoid a pure-pretraining causal claim.",
                ])


def _positive_integer(name, value):
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if isinstance(value, bool) or result < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return result


def estimate_training_budget(config, num_train_records, steps_per_epoch=None):
    """Estimate scheduled counts, including repetitions; never estimate accuracy.

    Both current samplers default to ceil(train_rows/total_batch) steps/epoch.
    An episode uses total_batch/2 on each side; its warmup concatenates both.
    Active FMEG uses two forwards and one additional inner gradient evaluation
    when adaptation is enabled. Row counts cannot establish equal unique input
    coverage, wall time, FLOPs, or memory cost across different samplers/modules.
    """
    records = _positive_integer("num_train_records", num_train_records)
    train = config["train"]
    batch = _positive_integer("batch_size", train["batch_size"])
    epochs = _positive_integer("epochs", train["epochs"])
    steps = math.ceil(records / batch) if steps_per_epoch is None else _positive_integer("steps_per_epoch", steps_per_epoch)
    factor = bool(config.get("fmeg", {}).get("enabled", False))
    if factor and batch % 2:
        raise ValueError("Factor episode batch_size must split into equal sides.")
    warmup = min(epochs, int(config.get("fmeg", {}).get("warmup_epochs", 0))) if factor else epochs
    if warmup < 0:
        raise ValueError("FMEG warmup cannot be negative.")
    active_steps = (epochs - warmup) * steps if factor else 0
    total_steps = epochs * steps
    heldout_observations = active_steps * (batch // 2)
    adaptation = bool(config.get("fmeg", {}).get("inner_loop", False))
    memory_observations = 0
    if config.get("cmsem", {}).get("enabled", False):
        memory_warmup = int(config["cmsem"]["memory_warmup_epochs"])
        for epoch in range(1, epochs + 1):
            if epoch > memory_warmup:
                memory_observations += steps * (batch // 2 if factor and epoch > warmup else batch)
    return dict(epochs=epochs, steps_per_epoch=steps, total_batch_size=batch,
                estimated_optimizer_steps=total_steps,
                estimated_row_observations=total_steps * batch,
                estimated_base_observations=total_steps * batch - heldout_observations,
                estimated_heldout_observations=heldout_observations,
                estimated_memory_update_observations=memory_observations,
                estimated_forward_calls=total_steps + active_steps,
                estimated_outer_backward_calls=total_steps,
                estimated_inner_gradient_evaluations=active_steps if adaptation else 0,
                sampler="factor_held_out" if factor else "category_balanced_identity",
                unique_observation_coverage=None,
                notes=["Counts include repeated rows; sampler distributions and unique coverage differ.",
                       "Forward call counts have different batch sizes; inner gradients add work. These are not equal-compute guarantees.",
                       "Actual optimizer steps/observations must come from completed training logs; aborted/skipped updates are not predicted."])
