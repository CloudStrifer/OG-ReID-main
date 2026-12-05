"""CLIP normalization with whole-object ReID resizing and an official reference.

The default stretches the complete observed crop to ``(height, width)``; it does
not remove an animal's head, a vehicle marking, or other evidence at the edges.
``clip_center_crop`` reproduces the geometry of OpenAI CLIP's square transform:
https://github.com/openai/CLIP/blob/main/clip/clip.py
Integer resize/crop rules follow torchvision's PIL transform implementation:
https://github.com/pytorch/vision/blob/main/torchvision/transforms/functional.py
No torchvision import is needed.
"""

from __future__ import annotations

import math
import operator
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch

from datasets.preprocessing import RandomErasing


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_PHOTOMETRIC_KEYS = frozenset({"datasets", "grayscale", "jitter", "blur", "erasing"})


def _probability(value, name):
    probability = float(value)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(f"{name} must be between zero and one")
    return probability


def photometric_options(value):
    """Validate a dataset-scoped photometric augmentation block.

    ``{"datasets": ["rgbnt201"], "grayscale": 0.3, "jitter": [0.4, 0.4, 0.4],
    "blur": 0.2, "erasing": 0.5}`` applies only to the listed dataset names, so
    other sources keep exactly the preprocessing they had before. Jitter holds
    the brightness/contrast/saturation deviation limits, not per-channel means.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("train.photometric must be a mapping")
    unknown = set(value) - _PHOTOMETRIC_KEYS
    if unknown:
        raise ValueError(f"Unsupported train.photometric keys: {sorted(unknown)}")
    datasets = value.get("datasets")
    if (not isinstance(datasets, (list, tuple)) or not datasets
            or any(not isinstance(name, str) or not name.strip() for name in datasets)):
        raise ValueError("train.photometric.datasets must be a nonempty list of dataset names")
    jitter = value.get("jitter", (0.0, 0.0, 0.0))
    if not isinstance(jitter, (list, tuple)) or len(jitter) != 3:
        raise ValueError("train.photometric.jitter must hold three deviation limits")
    return {
        "datasets": frozenset(str(name) for name in datasets),
        "grayscale": _probability(value.get("grayscale", 0.0), "train.photometric.grayscale"),
        "jitter": tuple(_probability(limit, "train.photometric.jitter") for limit in jitter),
        "blur": _probability(value.get("blur", 0.0), "train.photometric.blur"),
        "erasing": _probability(value.get("erasing", 0.0), "train.photometric.erasing"),
    }


class ClipImageTransform:
    """Return a normalized float32 CHW tensor from a PIL image.

    ``image_size`` is (height, width). ``resize`` preserves the full field of
    view by direct bicubic resizing. ``clip_center_crop`` accepts a square size
    and matches OpenAI CLIP's short-edge resize followed by center cropping.
    Horizontal flipping and optional random erasing apply only when ``train=True``.
    """

    def __init__(
        self,
        image_size: tuple[int, int] = (224, 224),
        train: bool = False,
        horizontal_flip_probability: float = 0.5,
        resize_mode: str = "resize",
        normalization: str = "clip",
        random_erasing_probability: float = 0.0,
        photometric: dict | None = None,
    ) -> None:
        if len(image_size) != 2:
            raise ValueError("image_size must contain positive integer (height, width)")
        try:
            size = tuple(operator.index(value) for value in image_size)
        except TypeError as error:
            raise ValueError("image_size must contain positive integer (height, width)") from error
        if any(value <= 0 for value in size):
            raise ValueError("image_size must contain positive integer (height, width)")
        probability = float(horizontal_flip_probability)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("horizontal_flip_probability must be between zero and one")
        if resize_mode not in {"resize", "clip_center_crop"}:
            raise ValueError("resize_mode must be 'resize' or 'clip_center_crop'")
        if resize_mode == "clip_center_crop" and size[0] != size[1]:
            raise ValueError("Official CLIP reference preprocessing requires a square image_size")
        self.image_size = size
        self.train = bool(train)
        self.horizontal_flip_probability = probability
        self.resize_mode = resize_mode
        if normalization not in {"clip", "imagenet"}:
            raise ValueError("normalization must be 'clip' or 'imagenet'")
        self.normalization = normalization
        mean, std = (CLIP_MEAN, CLIP_STD) if normalization == "clip" else (IMAGENET_MEAN, IMAGENET_STD)
        self._mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self._std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        erasing_probability = float(random_erasing_probability)
        if not math.isfinite(erasing_probability) or not 0 <= erasing_probability <= 1:
            raise ValueError("random_erasing_probability must be between zero and one")
        # Zero in normalized coordinates fills each channel with its normalization mean.
        self.random_erasing = (RandomErasing(probability=erasing_probability, mean=(0.0, 0.0, 0.0))
                               if self.train and erasing_probability > 0 else None)
        # Dataset-scoped augmentation: only the named sources receive it, and only
        # while training. Evaluation geometry stays identical for every dataset.
        photometric = photometric_options(photometric) if self.train else None
        self.photometric = photometric
        self.photometric_erasing = (RandomErasing(probability=photometric["erasing"], mean=(0.0, 0.0, 0.0))
                                    if photometric is not None and photometric["erasing"] > 0 else None)

    def _apply_photometric(self, image: Image.Image) -> Image.Image:
        """Grayscale, colour jitter and blur for the configured datasets only."""
        options = self.photometric
        if random.random() < options["grayscale"]:
            # Simulates a monochrome sensor, so colour can no longer identify a subject.
            image = image.convert("L").convert("RGB")
        brightness, contrast, saturation = options["jitter"]
        if brightness:
            image = ImageEnhance.Brightness(image).enhance(1.0 + random.uniform(-brightness, brightness))
        if contrast:
            image = ImageEnhance.Contrast(image).enhance(1.0 + random.uniform(-contrast, contrast))
        if saturation:
            image = ImageEnhance.Color(image).enhance(1.0 + random.uniform(-saturation, saturation))
        if random.random() < options["blur"]:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 2.0)))
        return image

    def __call__(self, image: Image.Image, dataset: str | None = None) -> torch.Tensor:
        if not isinstance(image, Image.Image):
            raise TypeError("ClipImageTransform expects a PIL.Image.Image")
        if self.train and random.random() < self.horizontal_flip_probability:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        photometric = self.photometric is not None and dataset in self.photometric["datasets"]
        if photometric:
            image = self._apply_photometric(image)
        target_height, target_width = self.image_size
        if self.resize_mode == "resize":
            image = image.resize((target_width, target_height), Image.Resampling.BICUBIC)
        else:
            width, height = image.size
            target = target_height
            # torchvision Resize(int) truncates the new long edge, not round().
            if width <= height:
                resized_width, resized_height = target, int(target * height / width)
            else:
                resized_width, resized_height = int(target * width / height), target
            if image.size != (resized_width, resized_height):
                image = image.resize((resized_width, resized_height), Image.Resampling.BICUBIC)
            # CenterCrop uses Python's ties-to-even round for odd differences.
            left = int(round((resized_width - target_width) / 2.0))
            top = int(round((resized_height - target_height) / 2.0))
            image = image.crop((left, top, left + target_width, top + target_height))
        # Match CLIP's conversion order (RGB after resize/crop).
        pixels = np.array(image.convert("RGB"), dtype=np.float32, copy=True) / 255.0
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
        tensor.sub_(self._mean).div_(self._std)
        if self.random_erasing is not None:
            tensor = self.random_erasing(tensor)
        if photometric and self.photometric_erasing is not None:
            tensor = self.photometric_erasing(tensor)
        return tensor

