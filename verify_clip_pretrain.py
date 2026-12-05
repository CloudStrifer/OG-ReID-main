"""Verify local CLIP visual weights against the original TorchScript encoder.

Example:
    python verify_clip_pretrain.py --threads 2

Relative paths are resolved from the project root. No weights are downloaded or
modified. The reference graph repairs follow the official CPU JIT loading code:
https://github.com/openai/CLIP/blob/main/clip/clip.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from model.clip_backbone import ClipVisionBackbone


PROJECT_ROOT = Path(__file__).resolve().parent
RANDOM_SEED = 17
RTOL = 2e-4
ATOL = 2e-4


def _project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def _node_value(node: Any, key: str) -> Any:
    # JIT attributes use typed accessors (i/s/t/etc.), as in OpenAI's loader.
    return getattr(node, node.kindOf(key))(key)


def _patch_reference_for_cpu(reference: Any) -> None:
    """Repair serialized CUDA and fp16 constants in memory, never on disk.

    torch.jit.load(map_location='cpu') relocates tensors but cannot rewrite
    device/dtype constants embedded in the original traced forward graphs.
    """
    device_holder = torch.jit.trace(
        lambda: torch.ones([]).to(torch.device("cpu")), example_inputs=[],
    )
    device_nodes = [
        node for node in device_holder.graph.findAllNodes("prim::Constant")
        if "Device" in repr(node)
    ]
    if not device_nodes:
        raise RuntimeError("Cannot construct the CPU device constant for JIT repair")
    device_node = device_nodes[-1]
    float_holder = torch.jit.trace(lambda: torch.ones([]).float(), example_inputs=[])
    float_conversion = float_holder.graph.findNode("aten::to")
    if float_conversion is None:
        raise RuntimeError("Cannot construct the float32 dtype constant for JIT repair")
    float_node = list(float_conversion.inputs())[1].node()

    def patch(module: Any) -> None:
        try:
            graphs = [module.graph] if hasattr(module, "graph") else []
        except RuntimeError:
            graphs = []
        if hasattr(module, "forward1"):
            graphs.append(module.forward1.graph)
        for graph in graphs:
            for node in graph.findAllNodes("prim::Constant"):
                if "value" in node.attributeNames() and str(_node_value(node, "value")).startswith("cuda"):
                    node.copyAttributes(device_node)
            for node in graph.findAllNodes("aten::to"):
                inputs = list(node.inputs())
                # dtype is argument one or two, depending on the aten::to overload.
                for position in (1, 2):
                    if position >= len(inputs):
                        continue
                    candidate = inputs[position].node()
                    if "value" in candidate.attributeNames() and _node_value(candidate, "value") == 5:
                        node_to_patch = candidate
                        node_to_patch.copyAttributes(float_node)

    reference.apply(patch)
    reference.float()


def verify_pretrained(weights: str | Path, output: str | Path, threads: int = 2) -> dict[str, Any]:
    """Run the real CPU comparison, save the report, and restore backend flags."""
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise ValueError("threads must be a positive integer")
    weights_path = _project_path(weights)
    output_path = _project_path(output)
    if output_path == weights_path:
        raise ValueError("The verification report must not overwrite the pretrained weights")
    previous_threads = torch.get_num_threads()
    previous_mkldnn = torch.backends.mkldnn.enabled
    try:
        torch.set_num_threads(threads)
        torch.backends.mkldnn.enabled = False
        torch.manual_seed(RANDOM_SEED)
        model, report = ClipVisionBackbone.from_pretrained(weights_path)
        # Load the original local archive separately; it is an independent
        # reference, not another invocation of the adapted encoder.
        reference = torch.jit.load(str(weights_path), map_location="cpu").eval()
        if not hasattr(reference, "visual"):
            raise ValueError("Native comparison requires the original full OpenAI CLIP JIT archive")
        _patch_reference_for_cpu(reference)
        with torch.no_grad():
            images = torch.randn(1, 3, 224, 224)
            expected = reference.visual(images)
            outputs = model(images)
            rectangular = model(torch.randn(1, 3, 256, 128))
        difference = (outputs["projected"] - expected).abs()
        max_absolute_error = difference.max().item()
        mean_absolute_error = difference.mean().item()
        cosine_similarity = torch.nn.functional.cosine_similarity(
            outputs["projected"], expected,
        ).item()
        torch.testing.assert_close(outputs["projected"], expected, rtol=RTOL, atol=ATOL)
        expected_shapes = {"global": (1, 768), "patches": (1, 128, 768), "projected": (1, 512)}
        for key, shape in expected_shapes.items():
            if tuple(rectangular[key].shape) != shape or not torch.isfinite(rectangular[key]).all():
                raise AssertionError(f"Unexpected rectangular {key} output: {rectangular[key].shape}")
        if rectangular["grid_size"] != (16, 8):
            raise AssertionError(f"Unexpected rectangular grid: {rectangular['grid_size']}")
        verification = {
            "checkpoint": report,
            "runtime": {
                "torch": torch.__version__, "device": "cpu", "dtype": "float32",
                "num_threads": threads, "random_seed": RANDOM_SEED, "mkldnn_enabled": False,
            },
            "native_comparison": {
                "reference": "Original local TorchScript visual after official OpenAI clip.load CPU device/dtype graph repairs",
                "input_shape": [1, 3, 224, 224], "passed": True,
                "max_absolute_error": max_absolute_error,
                "mean_absolute_error": mean_absolute_error,
                "cosine_similarity": cosine_similarity, "rtol": RTOL, "atol": ATOL,
                "backend_note": (
                    "The legacy archive and eager patch Conv2d failed with could not create a primitive "
                    "under the development Windows torch2.14.1+cpu oneDNN backend. This portable CPU "
                    "verification explicitly disables mkldnn for both native and rectangular forwards, "
                    "then restores its previous setting in finally. The backbone itself does not mutate backends."
                ),
            },
            "rectangular_forward": {
                "input_shape": [1, 3, 256, 128],
                "outputs": {
                    key: list(value.shape) if isinstance(value, torch.Tensor) else list(value)
                    for key, value in rectangular.items()
                },
                "passed": True,
            },
            "official_sources": [
                "https://github.com/openai/CLIP/blob/main/clip/model.py",
                "https://github.com/openai/CLIP/blob/main/clip/clip.py",
            ],
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(verification, indent=2, ensure_ascii=False), encoding="utf-8")
        return verification
    finally:
        torch.backends.mkldnn.enabled = previous_mkldnn
        torch.set_num_threads(previous_threads)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="pretrain_model/ViT-B-16.pt", help="Local original CLIP JIT archive")
    parser.add_argument("--output", default="logs/step2_verification/pretrained_verification.json", help="JSON report path")
    parser.add_argument("--threads", type=int, default=2, help="Positive CPU thread count (default: 2)")
    arguments = parser.parse_args()
    if arguments.threads < 1:
        parser.error("--threads must be positive")
    report = verify_pretrained(arguments.weights, arguments.output, arguments.threads)
    print(json.dumps({
        "sha256": report["checkpoint"]["sha256"],
        "visual_keys_loaded": report["checkpoint"]["visual_keys_loaded"],
        "native_max_absolute_error": report["native_comparison"]["max_absolute_error"],
        "native_passed": report["native_comparison"]["passed"],
        "rectangular_outputs": report["rectangular_forward"]["outputs"],
        "report": str(_project_path(arguments.output)),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
