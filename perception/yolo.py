from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics.utils.ops import scale_masks

from perception.types import Detection, Frame


def resolve_device(device="auto", *, deterministic=False):
    if device != "auto":
        return device
    if deterministic:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda:0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class YoloDetector:
    name = "ultralytics_yolo_segmentation"

    def __init__(
        self,
        weights: str | Path,
        *,
        device: str = "auto",
        image_size: int = 256,
        confidence_threshold: float = 0.25,
        max_detections: int = 300,
        deterministic: bool = False,
        seed: int = 0,
    ) -> None:
        import ultralytics
        from ultralytics import YOLO

        if deterministic:
            torch.manual_seed(seed)
            torch.use_deterministic_algorithms(True, warn_only=True)
        self.device = resolve_device(device, deterministic=deterministic)
        self.model = YOLO(str(weights))
        if self.model.task != "segment":
            raise ValueError(
                f"{weights} is a {self.model.task!r} model, expected 'segment'"
            )
        self.class_names = tuple(self.model.names[i] for i in sorted(self.model.names))
        self.version = ultralytics.__version__
        self.image_size = image_size
        self.confidence_threshold = confidence_threshold
        self.max_detections = max_detections
        # Warm up so first-call setup (weights to device, kernel compilation) stays out of latency.
        self.model.predict(
            np.zeros((image_size, image_size, 3), np.uint8),
            imgsz=image_size,
            device=self.device,
            verbose=False,
        )

    def detect(self, image: np.ndarray) -> list[Detection]:
        return self.detect_batch([image])[0]

    def detect_batch(self, images: Sequence[np.ndarray]) -> list[list[Detection]]:
        for image in images:
            Frame("validation", 0, 0.0, image)
        if not images:
            return []
        results = self.model.predict(
            [np.ascontiguousarray(image[..., ::-1]) for image in images],
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            max_det=self.max_detections,
            device=self.device,
            retina_masks=True,
            verbose=False,
        )
        return [detection_from_result(result) for result in results]


def detection_from_result(result: Any) -> list[Detection]:
    height, width = (int(value) for value in result.orig_shape)
    boxes = _numpy(result.boxes.xyxy) if result.boxes is not None else np.zeros((0, 4))
    confidences = _numpy(result.boxes.conf) if result.boxes is not None else np.zeros(0)
    classes = (
        _numpy(result.boxes.cls).astype(int)
        if result.boxes is not None
        else np.zeros(0, int)
    )
    masks = _original_masks(result, height, width)
    grouped: dict[
        tuple[float, ...], tuple[tuple[float, ...], dict[str, float], np.ndarray | None]
    ] = {}
    for index, (box, confidence, class_id) in enumerate(
        zip(boxes, confidences, classes, strict=True)
    ):
        key = tuple(float(v) for v in box)
        _, scores, _ = grouped.setdefault(
            key, (key, {}, None if masks is None else masks[index])
        )
        label = str(result.names[int(class_id)])
        scores[label] = max(scores.get(label, 0.0), float(confidence))
    return build_detections(width, height, list(grouped.values()))


def _original_masks(result, height, width):
    if result.masks is None or not len(result.masks.data):
        return None
    masks = _numpy(result.masks.data) > 0.5
    if masks.shape[1:] == (height, width):
        return masks

    # Undo letterboxing for results produced without retina_masks.
    batch = torch.as_tensor(masks[None], dtype=torch.float32)
    return scale_masks(batch, (height, width))[0].numpy() > 0.5


def _valid_candidates(width, height, candidates):
    kept = []
    for box, scores, mask in candidates:
        x0, x1 = (min(max(float(v), 0.0), width) for v in (box[0], box[2]))
        y0, y1 = (min(max(float(v), 0.0), height) for v in (box[1], box[3]))
        scores = {
            label: min(max(float(p), 0.0), 1.0) for label, p in scores.items() if p > 0
        }
        if x0 < x1 and y0 < y1 and scores:
            if mask is not None and mask.shape != (height, width):
                raise ValueError("mask dimensions must match the image")
            kept.append(((x0, y0, x1, y1), scores, mask))
    return sorted(kept, key=lambda item: -max(item[1].values()))


def build_detections(width, height, candidates) -> list[Detection]:
    kept = _valid_candidates(width, height, candidates)
    # Paint the strongest candidate last so it owns every overlapping pixel.
    instance_map = np.zeros((height, width), np.uint16)
    for i in reversed(range(len(kept))):
        mask = kept[i][2]
        if mask is not None:
            instance_map[mask.astype(bool)] = i + 1
    detections = []
    for i, (box, scores, mask) in enumerate(kept):
        total = sum(scores.values())
        scale = 1 / total if total > 1 else 1.0
        normalized = {
            label: p * scale
            for label, p in sorted(scores.items(), key=lambda kv: -kv[1])
        }
        pixels = instance_map == i + 1 if mask is not None else None
        if pixels is not None:
            if not pixels.any():
                pixels = None
            else:
                pixels.flags.writeable = False
        detections.append(
            Detection(
                f"det_{i:04d}",
                box,
                normalized,
                max(0.0, 1 - sum(normalized.values())),
                max(scores.values()),
                pixels,
            )
        )
    return detections


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    return (
        np.asarray(value, dtype=float) if not isinstance(value, np.ndarray) else value
    )
