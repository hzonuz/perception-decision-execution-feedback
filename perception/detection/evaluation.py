from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from perception.boxes import iou
from perception.detection.config import DetectorConfig


def evaluate_predictions(
    metadata_records: list[dict[str, Any]],
    predictions_by_image: dict[str, list[dict[str, Any]]],
    class_names: list[str],
    config: DetectorConfig,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]] | dict[str, Any]]]:
    ground_truths: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    image_sizes: dict[str, tuple[int, int]] = {}
    for record in metadata_records:
        image = record["image"]
        for item in record.get("objects", []):
            box = item.get("bounding_box")
            if box:
                image_sizes[image] = (box["image_width"], box["image_height"])
                ground_truths.append({**item, "image": image, "matched": False})
        for prediction in predictions_by_image.get(image, []):
            predictions.append({**prediction, "image": image, "matched": False})

    confusion = _match_detections(ground_truths, predictions, class_names, config.match_iou)
    per_class = _class_metrics(ground_truths, predictions, class_names)
    counts = Counter((item["image"], item["class_id"]) for item in ground_truths)
    crowded = [item for item in ground_truths if counts[item["image"], item["class_id"]] > 1]
    small = [
        item
        for item in ground_truths
        if item.get("area_pixels") is not None
        and item["image"] in image_sizes
        and item["area_pixels"] / math.prod(image_sizes[item["image"]])
        < config.small_area_fraction
    ]
    distant = [
        item
        for item in ground_truths
        if item.get("relative_depth") is not None
        and item["relative_depth"] >= config.distant_depth_threshold
    ]
    calibration = _calibration(predictions, config.calibration_bins)
    metrics = {
        "confidence_threshold": config.confidence_threshold,
        "match_iou": config.match_iou,
        "per_class": per_class,
        "recall_by_exact_class": _recall_by_exact_class(ground_truths),
        "small_object_recall": _recall(small),
        "recall_by_visibility_fraction": _fraction_recall(
            ground_truths, "visibility_fraction"
        ),
        "recall_by_occlusion_level": _fraction_recall(
            ground_truths, "occlusion_fraction"
        ),
        "crowded_same_class_recall": _recall(crowded),
        "calibration": calibration,
    }
    false_positives = [
        _public_prediction(item) for item in predictions if not item["matched"]
    ]
    false_negatives = [
        _public_truth(item) for item in ground_truths if not item["matched"]
    ]
    errors: dict[str, list[dict[str, Any]] | dict[str, Any]] = {
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "class_confusion": confusion,
        "transparent_object_failures": [
            item
            for item in false_negatives + false_positives
            if item.get("class_name") == "transparent_wall"
        ],
        "small_and_distant_object_failures": {
            "small_false_negatives": [
                _public_truth(item) for item in small if not item["matched"]
            ],
            "distant_false_negatives": [
                _public_truth(item) for item in distant if not item["matched"]
            ],
        },
        "calibration": calibration,
    }
    return metrics, errors


def _recall_by_exact_class(
    ground_truths: list[dict[str, Any]],
) -> dict[str, dict[str, int | float | None]]:
    by_exact_class: dict[str, list[dict[str, Any]]] = {}
    for item in ground_truths:
        name = item.get("exact_simulator_class")
        if name:
            by_exact_class.setdefault(name, []).append(item)
    return {name: _recall(items) for name, items in sorted(by_exact_class.items())}


def _fraction_recall(
    items: list[dict[str, Any]], field: str
) -> list[dict[str, int | float | str | None]]:
    buckets: list[tuple[str, float | None, float | None]] = [
        ("0.00-0.25", 0.0, 0.25),
        ("0.25-0.50", 0.25, 0.5),
        ("0.50-0.75", 0.5, 0.75),
        ("0.75-1.00", 0.75, 1.0000001),
        ("unknown", None, None),
    ]
    output = []
    for label, lower, upper in buckets:
        if lower is None:
            selected = [item for item in items if item.get(field) is None]
        else:
            selected = [item for item in items if item.get(field) is not None and lower <= item[field] < upper]
        output.append({"bucket": label, **_recall(selected)})
    return output


def _recall(items: list[dict[str, Any]]) -> dict[str, int | float | None]:
    matched = sum(bool(item["matched"]) for item in items)
    return {
        "objects": len(items),
        "matched": matched,
        "recall": _ratio(matched, len(items)),
    }


def _calibration(predictions: list[dict[str, Any]], bins: int) -> dict[str, Any]:
    if not predictions:
        return {
            "predictions": 0,
            "expected_calibration_error": None,
            "brier_score": None,
            "bins": [],
        }
    output = []
    ece = 0.0
    for index in range(bins):
        selected = [
            item
            for item in predictions
            if min(int(item["confidence"] * bins), bins - 1) == index
        ]
        if not selected:
            continue
        accuracy = sum(bool(item["matched"]) for item in selected) / len(selected)
        mean_confidence = sum(item["confidence"] for item in selected) / len(selected)
        ece += len(selected) / len(predictions) * abs(accuracy - mean_confidence)
        output.append(
            {
                "lower": index / bins,
                "upper": (index + 1) / bins,
                "count": len(selected),
                "accuracy": accuracy,
                "mean_confidence": mean_confidence,
            }
        )
    brier = sum(
        (item["confidence"] - float(bool(item["matched"]))) ** 2 for item in predictions
    ) / len(predictions)
    return {
        "predictions": len(predictions),
        "expected_calibration_error": ece,
        "brier_score": brier,
        "bins": output,
    }


def _class_metrics(ground_truths, predictions, class_names):
    per_class: dict[str, dict[str, int | float | None]] = {}
    for class_id, class_name in enumerate(class_names):
        truth = [item for item in ground_truths if item["class_id"] == class_id]
        predicted = [item for item in predictions if item["class_id"] == class_id]
        true_positive = sum(bool(item["matched"]) for item in predicted)
        false_positive = len(predicted) - true_positive
        false_negative = len(truth) - sum(bool(item["matched"]) for item in truth)
        per_class[class_name] = {
            "true_positives": true_positive,
            "false_positives": false_positive,
            "false_negatives": false_negative,
            "precision": _ratio(true_positive, true_positive + false_positive),
            "recall": _ratio(true_positive, true_positive + false_negative),
        }
    return per_class


def _match_detections(truths, predictions, class_names, threshold):
    labels = [*class_names, "__background__", "__missed__"]
    matrix = {label: dict.fromkeys(labels, 0) for label in labels}
    truths_by_image = defaultdict(list)
    predictions_by_image = defaultdict(list)
    for truth in truths:
        truths_by_image[truth["image"]].append(truth)
    for prediction in predictions:
        predictions_by_image[prediction["image"]].append(prediction)

    for image in truths_by_image.keys() | predictions_by_image.keys():
        actual = truths_by_image[image]
        detected = predictions_by_image[image]
        # Higher indices win equal overlaps, as in the original evaluation reports.
        pairs = sorted(
            (iou(pred["bbox"], _metadata_box(truth)), pred_idx, truth_idx)
            for pred_idx, pred in enumerate(detected)
            for truth_idx, truth in enumerate(actual)
        )
        # Confusion counts misclassified matches. Precision and recall require the same class.
        used_predictions = set()
        used_truths = set()
        for overlap, pred_idx, truth_idx in reversed(pairs):
            if overlap < threshold:
                break
            pred = detected[pred_idx]
            truth = actual[truth_idx]
            if pred_idx not in used_predictions and truth_idx not in used_truths:
                used_predictions.add(pred_idx)
                used_truths.add(truth_idx)
                matrix[truth["class_name"]][pred["class_name"]] += 1
            if pred["class_id"] == truth["class_id"] and not pred["matched"] and not truth["matched"]:
                pred["matched"] = truth["matched"] = True

        for index, truth in enumerate(actual):
            if index not in used_truths:
                matrix[truth["class_name"]]["__missed__"] += 1
        for index, pred in enumerate(detected):
            if index not in used_predictions:
                matrix["__background__"][pred["class_name"]] += 1
    return {"labels": labels, "matrix": matrix}


def _metadata_box(item: dict[str, Any]) -> list[float]:
    box = item["bounding_box"]
    return [box["x_min"], box["y_min"], box["x_max"], box["y_max"]]


def _public_prediction(item: dict[str, Any]) -> dict[str, Any]:
    return {
        key: item[key]
        for key in ("image", "class_id", "class_name", "confidence", "bbox")
    }


def _public_truth(item: dict[str, Any]) -> dict[str, Any]:
    return {
        key: item.get(key)
        for key in (
            "image",
            "instance_id",
            "class_id",
            "class_name",
            "bounding_box",
            "area_pixels",
            "visibility_fraction",
            "occlusion_fraction",
            "relative_depth",
        )
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None
