"""Inspect or sequentially run controlled ablations; planning never trains."""
from argparse import ArgumentParser
import copy
import json
from pathlib import Path
import subprocess
import sys

from check_environment import validate_batch_plan
from utils.experiment_specs import (DEFAULT_CATALOG, estimate_training_budget,
    load_experiment_catalog, load_experiment_config, validate_experiment_catalog)


REPOSITORY = Path(__file__).resolve().parent


def build_plan(catalog_path=DEFAULT_CATALOG, *, output_root="logs/ablations", experiment_ids=None,
               num_train_records=None, device="auto", smoke=False, max_steps=None,
               evaluate=False, eval_config="configs/evaluation/unified.json", python_executable=None,
               nproc_per_node=1, manifests=None, data_root=None, pretrained=None):
    """Build argv and budget metadata without creating models or subprocesses."""
    if max_steps is not None and (isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1):
        raise ValueError("max_steps must be a positive integer")
    if isinstance(nproc_per_node, bool) or not isinstance(nproc_per_node, int) or nproc_per_node < 1:
        raise ValueError("nproc_per_node must be a positive integer")
    validation = validate_experiment_catalog(catalog_path, check_weights=False)
    catalog = load_experiment_catalog(catalog_path)
    names = {entry["id"] for entry in catalog["experiments"]}
    if experiment_ids is not None and set(experiment_ids) - names:
        raise ValueError(f"Unknown experiments: {sorted(set(experiment_ids) - names)}")
    chosen = set(experiment_ids) if experiment_ids is not None else names
    root = Path(output_root).resolve()
    executable = str(python_executable or sys.executable)
    overrides = {key: str(Path(value).resolve()) for key, value in (
        ("manifests", manifests), ("data_root", data_root), ("pretrained", pretrained)) if value is not None}
    steps = max_steps if max_steps is not None else 2 if smoke else None
    experiments = []
    for entry in catalog["experiments"]:
        if entry["id"] not in chosen:
            continue
        config = load_experiment_config(entry["config_path"])
        for key in ("manifests", "data_root"):
            if key in overrides:
                config[key] = overrides[key]
        if "pretrained" in overrides:
            config["model"]["pretrained"] = overrides["pretrained"]
        output = root / entry["id"]
        missing_resources = []
        if not Path(config["model"]["pretrained"]).is_file():
            missing_resources.append(dict(kind="pretrained", reason=f"Missing pretrained checkpoint: {config['model']['pretrained']}"))
        if not (Path(config["manifests"]) / "index.json").is_file():
            missing_resources.append(dict(kind="manifests", reason=f"Missing manifest index: {config['manifests']}"))
        if config.get("data_root") and not Path(config["data_root"]).is_dir():
            missing_resources.append(dict(kind="data_root", reason=f"Missing data root: {config['data_root']}"))
        if evaluate and not Path(eval_config).is_file():
            missing_resources.append(dict(kind="eval_config", reason=f"Missing evaluation config: {eval_config}"))
        missing = [item["reason"] for item in missing_resources]
        status = entry["status"] if entry["status"] == "pending" or not missing else "missing_resource"
        reasons = list(entry.get("pending_reasons", [])) if status == "pending" else missing
        prefix = ([executable, "-m", "torch.distributed.run", "--standalone", "--nnodes", "1",
                   "--nproc-per-node", str(nproc_per_node)] if nproc_per_node > 1 else [executable])
        command = [*prefix, str(REPOSITORY / "train_baseline.py"), "--config", entry["config_path"],
                   "--output", str(output), "--device", device, "--no-evaluate"]
        for key, value in overrides.items():
            command += ["--" + key.replace("_", "-"), value]
        scheduled = copy.deepcopy(config)
        if smoke:
            smoke_batch = 8 * nproc_per_node
            command += ["--smoke", "--batch-size", str(smoke_batch), "--num-instances", "2", "--num-workers", "0",
                        "--cue-warmup-epochs", "0", "--memory-warmup-epochs", "0", "--fmeg-warmup-epochs", "0"]
            scheduled["train"].update(epochs=1, batch_size=smoke_batch, num_instances=2, num_workers=0)
            scheduled["idpel"]["cue_warmup_epochs"] = 0
            scheduled["cmsem"]["memory_warmup_epochs"] = 0
            scheduled["fmeg"]["warmup_epochs"] = 0
        try:
            batch_plan = validate_batch_plan(scheduled, nproc_per_node)
        except ValueError as error:
            raise ValueError(f"{entry['id']}: invalid distributed batch plan: {error}") from error
        if steps is not None:
            command += ["--max-steps", str(steps)]
        rows = num_train_records
        if rows is None:
            summary_path = Path(config["manifests"]) / "summary.json"
            if summary_path.is_file():
                rows = json.loads(summary_path.read_text(encoding="utf-8")).get("training", {}).get("observations")
        budget = estimate_training_budget(scheduled, rows, steps_per_epoch=steps) if rows is not None else None
        if budget is not None:
            budget.update(world_size=nproc_per_node, local_batch_size=batch_plan["local_batch_size"],
                forward_calls_scope="per_rank",
                estimated_all_rank_forward_calls=budget["estimated_forward_calls"] * nproc_per_node,
                estimated_all_rank_outer_backward_calls=budget["estimated_outer_backward_calls"] * nproc_per_node,
                estimated_all_rank_inner_gradient_evaluations=budget["estimated_inner_gradient_evaluations"] * nproc_per_node)
        effective_config = copy.deepcopy(scheduled)
        # Smoke executes one epoch but preserves the formal target in checkpoints.
        effective_config["train"]["epochs"] = config["train"]["epochs"]
        eval_command = None
        if evaluate:
            eval_command = [executable, str(REPOSITORY / "evaluate.py"), "--checkpoint", str(output / "checkpoint_last.pth"),
                "--config", str(Path(eval_config).resolve()), "--output", str(output / "evaluation"),
                "--device", device, "--experiment-id", entry["id"]]
            for key in ("manifests", "data_root"):
                if key in overrides:
                    eval_command += ["--" + key.replace("_", "-"), overrides[key]]
            if smoke or steps is not None:
                eval_command += ["--diagnostic"]
        validation["resources"][entry["id"]] = dict(pretrained_exists=Path(config["model"]["pretrained"]).is_file(),
            pretrained=config["model"]["pretrained"], manifests=config["manifests"], data_root=config.get("data_root"))
        experiments.append(dict(id=entry["id"], status=status, declared_status=entry["status"], reason="; ".join(reasons),
            comparison_group=entry.get("comparison_group"), pretraining=entry.get("pretraining"),
            config_path=entry["config_path"], output=str(output), train_command=command,
            eval_command=eval_command, budget=budget, effective_config=effective_config,
            missing_resources=missing_resources, batch_plan=batch_plan))
    return dict(format_version=1, catalog_path=catalog["catalog_path"], output_root=str(root),
        smoke=smoke, max_steps_per_epoch=steps, nproc_per_node=nproc_per_node,
        path_overrides=overrides, validation=validation, experiments=experiments,
        notes=["Planning never trains; use --run explicitly to execute this schedule.",
               "All datasets within one experiment use checkpoint_last.pth, never dataset-specific selected epochs.",
               "Budgets count scheduled rows, not unique coverage or equal compute; inner adaptation adds work.",
               "Smoke and step-limited runs remain diagnostics and do not replace formal 60-epoch experiments.",
               "The configured batch is global. Smoke uses 8 rows per rank; formal batches are never silently increased.",
               "Evaluation always uses one process. Multi-process batch mining and inner adaptation remain local to each rank.",
               "Resume uses the checkpoint model and may relocate input paths; actual manifest fingerprints are checked by training.",
               "Plan budgets describe a fresh schedule, not the remaining work of a resumed checkpoint."])


def _validate_resume(entry, plan):
    from train_baseline import checkpoint_metadata
    checkpoint = Path(entry["output"]) / "checkpoint_last.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Resume requires checkpoint_last.pth: {checkpoint.parent}")
    metadata = checkpoint_metadata(checkpoint, include_memory=False)
    saved = metadata["config"]
    if saved.get("experiment", {}).get("id") != entry["id"]:
        raise ValueError(f"Resume checkpoint experiment does not match {entry['id']}")
    def compare(expected, actual, path):
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                raise ValueError(f"Resume configuration mismatch: {path}")
            for key, value in expected.items():
                if key not in actual:
                    raise ValueError(f"Resume checkpoint lacks {path}.{key}")
                compare(value, actual[key], f"{path}.{key}")
        elif expected != actual:
            raise ValueError(f"Resume configuration mismatch: {path}: {actual!r} != {expected!r}")
    expected = entry["effective_config"]
    for section in ("version", "seed", "input", "train", "eval", "idpel", "cmsem", "fmeg"):
        compare(expected.get(section), saved.get(section), section)
    # Host paths can move to Ubuntu; the saved checkpoint already contains its
    # visual weights, and main checks the actual ordered manifest fingerprint.
    compare({key: value for key, value in expected["model"].items() if key != "pretrained"},
            saved.get("model"), "model")
    runtime = saved.get("runtime", {})
    distributed = (metadata.get("extra") or {}).get("distributed_state")
    recorded_world = runtime.get("distributed", {}).get("world_size", 1)
    if distributed is not None:
        recorded_world = distributed.get("world_size")
        runtime_world = runtime.get("distributed", {}).get("world_size", recorded_world)
        if runtime_world != recorded_world:
            raise ValueError("Resume checkpoint world_size metadata is inconsistent")
    if isinstance(recorded_world, bool) or not isinstance(recorded_world, int) or recorded_world < 1:
        raise ValueError("Resume checkpoint world_size is invalid")
    trained = metadata["epoch"] > 0 or metadata["global_step"] > 0
    if (trained or distributed is not None) and recorded_world != plan.get("nproc_per_node", 1):
        raise ValueError("Resume checkpoint world_size differs from the requested experiment plan")
    if bool(runtime.get("smoke")) != bool(plan["smoke"]) or runtime.get("max_steps_per_epoch") != plan["max_steps_per_epoch"]:
        raise ValueError("Resume smoke/step limits differ from the requested experiment plan")
    if not plan["smoke"] and plan["max_steps_per_epoch"] is None and runtime.get("limited_training"):
        raise ValueError("A previously limited checkpoint cannot be promoted to a formal ablation by the runner")


def execute_plan(plan, *, resume=False):
    """Run checked argument lists sequentially, preserving existing output files."""
    def runnable(entry):
        # A resumable checkpoint is self-contained: its original pretrained file
        # may be absent on the new host. Other missing resources still block.
        return entry["status"] == "ready" or (resume and entry.get("declared_status") == "ready"
            and entry.get("missing_resources") and all(resource["kind"] == "pretrained"
                for resource in entry["missing_resources"]))
    ready = [entry for entry in plan["experiments"] if runnable(entry)]
    # Validate every destination before starting any work.
    for entry in ready:
        output = Path(entry["output"])
        if resume:
            _validate_resume(entry, plan)
        elif output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise FileExistsError(f"Experiment output is not empty: {output}. Choose a new output root or --resume.")
    results = []
    for entry in plan["experiments"]:
        if not runnable(entry):
            results.append(dict(id=entry["id"], status="skipped", reason=entry["reason"]))
            continue
        command = list(entry["train_command"])
        if resume:
            command += ["--resume", str(Path(entry["output"]) / "checkpoint_last.pth")]
            # main restores its saved config first. Reapply this host's resolved
            # paths even when they came from the config rather than CLI overrides.
            effective = entry["effective_config"]
            for key, value in (("manifests", effective.get("manifests")),
                               ("data-root", effective.get("data_root")),
                               ("pretrained", effective["model"].get("pretrained"))):
                if value is not None and "--" + key not in command:
                    command += ["--" + key, str(value)]
        subprocess.run(command, check=True, cwd=REPOSITORY)
        if entry["eval_command"] is not None:
            subprocess.run(entry["eval_command"], check=True, cwd=REPOSITORY)
        results.append(dict(id=entry["id"], status="completed", output=entry["output"]))
    return dict(format_version=1, experiments=results)


def write_plan(plan):
    output = Path(plan["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "experiment_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# 消融实验运行计划", "", "仅生成计划不会启动训练。短跑结果不作为论文性能。", "",
             "| 实验 | 状态 | 预计更新次数 | 预计观测条数（含重复） | 额外内循环梯度次数 | 原因 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for entry in plan["experiments"]:
        budget = entry["budget"] or {}
        lines.append("| " + " | ".join(str(value).replace("|", "\\|") for value in (
            entry["id"], entry["status"], budget.get("estimated_optimizer_steps", "—"),
            budget.get("estimated_row_observations", "—"), budget.get("estimated_inner_gradient_evaluations", "—"), entry["reason"])) + " |")
    lines += ["", "观测条数包含重复采样；普通采样和因子留出采样不保证相同唯一图像覆盖。相同轮数不表示计算量相同。", ""]
    (output / "experiment_plan.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Default: inspect only")
    mode.add_argument("--run", action="store_true", help="Actually launch sequential experiments")
    parser.add_argument("--experiments", nargs="+")
    parser.add_argument("--output-root", default="logs/ablations")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--nproc-per-node", type=int, default=1)
    parser.add_argument("--manifests")
    parser.add_argument("--data-root")
    parser.add_argument("--pretrained")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--eval-config", default="configs/evaluation/unified.json")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    plan = build_plan(args.catalog, output_root=args.output_root, experiment_ids=args.experiments,
        device=args.device, smoke=args.smoke, max_steps=args.max_steps, evaluate=args.evaluate, eval_config=args.eval_config,
        nproc_per_node=args.nproc_per_node, manifests=args.manifests, data_root=args.data_root, pretrained=args.pretrained)
    write_plan(plan)
    for entry in plan["experiments"]:
        print(f"{entry['id']}: {entry['status']} {entry['reason']}", flush=True)
    if args.run:
        result = execute_plan(plan, resume=args.resume)
        (Path(plan["output_root"]) / "execution.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return plan


if __name__ == "__main__":
    main()
