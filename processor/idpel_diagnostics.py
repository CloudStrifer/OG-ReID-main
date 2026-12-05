"""Inspect learned local weights on a real image without identity labels."""
from __future__ import annotations

import html
import json
from pathlib import Path

import torch


def export_idpel_diagnostics(model, loaders, device, output_dir):
    """Save six attention grids and actual fusion attention as JSON and SVG.

    These maps show where queries attend; they are not segmentation masks or
    calibrated probabilities of occlusion. Only a fixed test image is forwarded;
    no labels, gradients, memory or optimizer updates are used.
    """
    task = next((task for entries in loaders["tests"].values() for task in entries.values()), None)
    if task is None:
        return None
    sample = task["loader"].dataset[0]
    was_training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            result = model(sample["images"].unsqueeze(0).to(device))
        h, w = result["grid_size"]
        part_names = ["horizontal_top", "horizontal_middle", "horizontal_bottom",
                      "vertical_left", "vertical_middle", "vertical_right"]
        attention = result["part_attention"][0].float().cpu()
        weights = result["reliability_weights"][0].float().cpu()
        fusion = result["fusion_attention"][0].float().cpu()
        data = dict(sample_id=task["records"][0].sample_id, path=task["records"][0].path,
                    grid_size=[h, w], part_names=part_names,
                    weights=weights.tolist(), reliability_logits=result["reliability_logits"][0].float().cpu().tolist(),
                    part_norms=result["parts"][0].float().norm(dim=-1).cpu().tolist(),
                    part_attention=attention.tolist(), fusion_attention=fusion.tolist(),
                    embedding_norm=float(result["embedding"][0].float().norm().cpu()),
                    reliability_enabled=model.reliability_enabled,
                    note="Inference attention, not segmentation/visibility ground truth; no labels used.")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "idpel_diagnostics.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        cell, panel_w, panel_h = 12, max(240, w * 12 + 28), h * 12 + 66
        width, height = panel_w * 3, panel_h * 2 + 65
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
               '<rect width="100%" height="100%" fill="#f5f7fb"/>',
               '<g font-family="sans-serif" fill="#14213d">',
               '<text x="16" y="24" font-size="18">IDPEL: six local queries</text>',
               f'<text x="16" y="45" font-size="12">{html.escape(str(data["path"]))[:105]}</text>']
        for k, name in enumerate(part_names):
            x, y = (k % 3) * panel_w + 16, (k // 3) * panel_h + 65
            svg.append(f'<text x="{x}" y="{y}" font-size="13">{name}: w={weights[k]:.4f}</text>')
            values = attention[k].reshape(h, w)
            low, high = float(values.min()), float(values.max())
            for row in range(h):
                for col in range(w):
                    t = (float(values[row, col]) - low) / max(high - low, 1e-12)
                    color = f'rgb({int(240-215*t)},{int(245-115*t)},{int(250-30*t)})'
                    svg.append(f'<rect x="{x+col*cell}" y="{y+10+row*cell}" width="{cell}" height="{cell}" fill="{color}"/>')
        svg.append(f'<text x="16" y="{height-12}" font-size="12">Each panel is scaled independently. Attention is not a segmentation mask.</text>')
        svg.extend(['</g></svg>'])
        (output_dir / "idpel_attention.svg").write_text("\n".join(svg), encoding="utf-8")
        return data
    finally:
        model.train(was_training)
