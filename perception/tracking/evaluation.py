from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping

from perception.boxes import iou
from perception.privileged_capture.models import CaptureFrame


def identity_metrics(
    tracks: Iterable[tuple[int, list]],
    ground_truth: Mapping[int, CaptureFrame],
    *,
    min_iou: float = 0.5,
    min_visibility: float = 0.2,
    min_matches: int = 10,
) -> dict:
    ids: dict[str, set[str]] = defaultdict(set)
    matches: Counter[str] = Counter()
    last: dict[str, str] = {}
    causes: Counter[str] = Counter()
    visible_objects = 0
    for index, frame in tracks:
        truth = ground_truth.get(index)
        if truth is None:
            continue
        alive = {track.id: track for track in frame}
        objects = []
        for obj in truth.objects:
            box = obj.bounding_box
            if box is not None and (obj.visibility_fraction or 0.0) >= min_visibility:
                objects.append((obj.instance_id, (box.x_min, box.y_min, box.x_max, box.y_max)))
        visible_objects += len(objects)
        pairs = sorted(
            (iou(track.box, box), track.id, instance)
            for track in frame if track.detector_id is not None
            for instance, box in objects
        )
        used_tracks, used_objects = set(), set()
        for overlap, track_id, instance in reversed(pairs):
            if overlap < min_iou or track_id in used_tracks or instance in used_objects:
                continue
            used_tracks.add(track_id)
            used_objects.add(instance)
            ids[instance].add(track_id)
            matches[instance] += 1
            previous = last.get(instance)
            if previous is not None and previous != track_id:
                old = alive.get(previous)
                if old is None:
                    causes["previous track archived or terminated"] += 1
                elif old.detector_id is not None:
                    causes["previous track took another detection"] += 1
                else:
                    causes[
                        f"previous track alive but unmatched ({old.visibility})"
                    ] += 1
            last[instance] = track_id
    kept = [i for i in ids if matches[i] >= min_matches]
    counts = [len(ids[instance]) for instance in kept]
    matched = sum(matches[instance] for instance in kept)
    return {
        "instances": len(kept),
        "matched_observations": matched,
        "visible_observations": visible_objects,
        "id_switches": sum(causes.values()),
        "ids_per_instance_median": statistics.median(counts) if counts else None,
        "ids_per_instance_max": max(counts, default=None),
        "matched_frames_per_id": matched / sum(counts) if counts else None,
        "switch_causes": dict(causes.most_common()),
        "per_instance": {
            i: {"ids": len(ids[i]), "matched_frames": matches[i]} for i in kept
        },
    }
