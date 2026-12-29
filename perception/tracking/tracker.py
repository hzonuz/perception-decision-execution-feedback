from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from perception.types import Frame, Detection, Track, VISIBLE
from perception.ontology import Ontology

_SEEN = VISIBLE


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    min_iou: float
    reid_distance: float  # multiples of the largest observed box diagonal
    reid_image_fraction: float  # minimum search radius as a fraction of image width
    min_class_similarity: float
    relabel_iou: float
    max_scale_change: float
    initial_existence: float
    hit_gain: float  # on a hit: p += (1 - p) x hit_gain x confidence
    occluded_decay: float
    out_of_view_decay: float
    lost_decay: float
    unobservable_decay: float
    archive_existence: float
    min_misses_to_archive: int
    class_memory: int  # class belief averages at most this many recent observations
    velocity_smoothing: float  # EMA weight on the previous velocity
    partial_coverage: float
    occlusion_coverage: float
    out_of_view_fraction: float  # predicted-box area fraction inside the frame
    edge_margin_px: float
    collection_area_fraction: float | None  # None disables observable termination
    termination_misses: int
    min_hits_to_terminate: int
    moving_speed_px_s: float
    blackout_max_mean: float
    # Calibrated at 25.5 px per turn on 256 px captures. Recheck if the decision period changes.
    rotation_shift_fraction: float

    @classmethod
    def from_json_file(cls, path: str | Path) -> "TrackerConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("tracker configuration must be a JSON object")
        try:
            config = cls(**raw)
        except TypeError as exc:
            raise ValueError(f"invalid tracker configuration: {exc}") from exc
        config.validate()
        return config

    def validate(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if value is None and item.name == "collection_area_fraction":
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
            ):
                raise ValueError(f"{item.name} must be a finite number")
        unit = (
            "rotation_shift_fraction",
            "min_iou",
            "reid_image_fraction",
            "min_class_similarity",
            "relabel_iou",
            "initial_existence",
            "hit_gain",
            "occluded_decay",
            "out_of_view_decay",
            "lost_decay",
            "unobservable_decay",
            "archive_existence",
            "velocity_smoothing",
            "partial_coverage",
            "occlusion_coverage",
            "out_of_view_fraction",
        )
        for name in unit:
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in (
            "min_misses_to_archive",
            "class_memory",
            "termination_misses",
            "min_hits_to_terminate",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_scale_change < 1:
            raise ValueError("max_scale_change must be >= 1")
        if self.min_misses_to_archive < 2:
            raise ValueError(
                "min_misses_to_archive must be >= 2: one missed frame never deletes a track"
            )


def collectable_classes(ontology: Ontology) -> frozenset[str]:
    return frozenset(
        m.semantic_class
        for m in ontology.simulator_mappings
        if "collectable" in m.functional_types
    )


def action_camera_shift(
    action: tuple[int | None, int | None] | None, width: int, config: TrackerConfig
) -> tuple[float, float]:
    rotate = None if action is None else action[1]
    step = config.rotation_shift_fraction * width
    return ({1: -step, 2: step}.get(rotate, 0.0), 0.0)


def is_blackout(image: np.ndarray, config: TrackerConfig) -> bool:
    return float(image.mean()) <= config.blackout_max_mean


@dataclass(slots=True)
class _Track:
    track_id: str
    box: tuple[float, float, float, float]  # last observed
    mask: np.ndarray | None
    predicted: np.ndarray  # xyxy, extrapolated through misses
    size: float  # largest observed box diagonal
    labels: dict[str, float]
    unknown: float
    observations: int
    existence: float
    last_seen: tuple[str, int, float]
    velocity: np.ndarray | None = None
    hits: int = 1
    misses: int = 0
    consecutive_misses: int = 0
    age: int = 1
    vanished_close: int = 0
    tracker_confidence: float | None = None
    state: str = "visible"
    occluder: str | None = None
    pending_termination: str | None = None
    last_partial: bool = False  # last observed box was truncated/covered
    ego_since_seen: np.ndarray = field(
        default_factory=lambda: np.zeros(2)
    )  # camera shift since last hit


class Tracker:
    def __init__(
        self, config: TrackerConfig, ontology: Ontology | frozenset[str] = frozenset()
    ) -> None:
        config.validate()
        self.config = config
        self.terminable_classes = (
            collectable_classes(ontology)
            if isinstance(ontology, Ontology)
            else frozenset(ontology)
        )
        self._tracks: dict[str, _Track] = {}
        self._stamp: tuple[str, int, float] | None = None
        self._next_id = 0

    def terminate(self, track_id: str, reason: str) -> None:
        self._tracks[track_id].pending_termination = reason

    def update(
        self,
        frame: Frame,
        detections: list[Detection],
        *,
        observable: bool | None = None,
        camera_shift: tuple[float, float] | None = None,
        collected_classes: frozenset[str] = frozenset(),
    ) -> list[Track]:
        height, width = frame.image.shape[:2]
        if len({d.id for d in detections}) != len(detections):
            raise ValueError("detection IDs must be unique within a frame")
        for detection in detections:
            if detection.box[2] > width or detection.box[3] > height:
                raise ValueError("detection box exceeds the frame")
            if detection.mask is not None and detection.mask.shape != (height, width):
                raise ValueError("detection mask dimensions must match the frame")
        stamp = (frame.episode, frame.index, frame.time)
        if observable is None:
            observable = not is_blackout(frame.image, self.config)
        if camera_shift is None:
            camera_shift = action_camera_shift(
                frame.agent.action if frame.agent else None,
                frame.image.shape[1],
                self.config,
            )
        if self._stamp is None or stamp[0] != self._stamp[0]:
            self._tracks, self._next_id, dt = {}, 0, 0.0
        else:
            dt = stamp[2] - self._stamp[2]
            if stamp[1] <= self._stamp[1] or dt <= 0:
                raise ValueError(
                    f"frame stamps must strictly increase: {self._stamp} -> {stamp}"
                )
        self._stamp = stamp
        shift = np.asarray(camera_shift, float)
        for track in self._tracks.values():
            track.age += 1
            motion = shift if track.velocity is None else shift + track.velocity * dt
            track.predicted = track.predicted + np.tile(motion, 2)
            track.ego_since_seen = track.ego_since_seen + shift

        lifecycle: dict[str, str] = {}
        scores: dict[str, float] = {}
        detector_ids: dict[str, str] = {}
        visibility: dict[str, float | None] = {}
        if observable:
            objects = detections
            det_masks = [o.mask for o in objects]
            matches = self._associate(objects, width)
            owner: dict[int, str] = {}
            for det_index, (track_id, score) in matches.items():
                owner[det_index] = track_id
                scores[track_id] = score
            for det_index, item in enumerate(objects):
                if det_index in owner:
                    continue
                duplicate = next(
                    (
                        owner[j]
                        for j in owner
                        if _iou(_xyxy(objects[j].box), _xyxy(item.box))
                        >= self.config.relabel_iou
                    ),
                    None,
                )
                if (
                    duplicate is None
                ):  # NMS-free detectors can emit near-identical boxes: track them once
                    owner[det_index] = self._create(item, stamp)
                    lifecycle[owner[det_index]] = "created"
            duplicates = [i for i in range(len(objects)) if i not in owner]
            for det_index, item in enumerate(objects):
                if det_index in duplicates:
                    continue
                track = self._tracks[owner[det_index]]
                detector_ids[track.track_id] = item.id
                visibility[track.track_id] = item.confidence
                full_box = (
                    track.predicted if track.track_id in scores else _xyxy(item.box)
                )
                cover, occluder = self._coverage(
                    full_box, det_index, objects, det_masks, owner, width, height
                )
                partial = (
                    _touches_edge(item.box, self.config.edge_margin_px, width, height)
                    or cover >= self.config.partial_coverage
                )
                if track.track_id in scores:
                    lifecycle[track.track_id] = (
                        "updated" if track.state in _SEEN else "reappeared"
                    )
                    self._hit(track, item, stamp, scores[track.track_id], partial)
                track.state = "partially_visible" if partial else "visible"
                track.last_partial = partial
                track.occluder = (
                    occluder
                    if partial and cover >= self.config.partial_coverage
                    else None
                )
            matched = set(owner.values())
            for track in self._tracks.values():
                if track.track_id not in matched:
                    lifecycle[track.track_id] = "missed"
                    self._miss(track, objects, det_masks, owner, width, height)
            if collected_classes:
                # Only a missing goal can explain a pickup.
                missing = [
                    t for t in self._tracks.values()
                    if t.track_id not in matched and t.labels
                    and max(t.labels, key=t.labels.get) in collected_classes
                ]
                # Allow a goal to slip below the frame just before contact.
                candidates = [
                    t for t in missing
                    if t.consecutive_misses == 1 or (
                        t.consecutive_misses <= self.config.termination_misses
                        and t.box[3] >= height - self.config.edge_margin_px
                    )
                ]
                if candidates and not any(t.pending_termination for t in missing):
                    nearest = max(candidates, key=lambda t: (t.box[3], t.last_seen))
                    nearest.pending_termination = "collected"
        else:
            for track in self._tracks.values():
                lifecycle[track.track_id] = "missed"
                track.state = "unobservable"
                track.existence *= self.config.unobservable_decay

        for track in self._tracks.values():
            if track.pending_termination is not None:
                track.state, track.existence = "terminated", 0.0
                lifecycle[track.track_id] = "terminated"
            elif (
                observable
                and track.track_id not in detector_ids
                and track.consecutive_misses >= self.config.min_misses_to_archive
                and track.existence < self.config.archive_existence
            ):
                lifecycle[track.track_id] = "archived"
        states = tuple(
            self._state(
                track,
                stamp,
                lifecycle[track.track_id],
                scores.get(track.track_id),
                detector_ids.get(track.track_id),
                visibility.get(track.track_id),
                height,
            )
            for track in self._tracks.values()
        )
        self._tracks = {
            key: track
            for key, track in self._tracks.items()
            if lifecycle[key] not in ("archived", "terminated")
        }
        return list(states)

    def _associate(
        self, objects: list[Detection], width: int
    ) -> dict[int, tuple[str, float]]:
        tracks = list(self._tracks.values())
        pairs = []
        for det_index, item in enumerate(objects):
            box = _xyxy(item.box)
            for track in tracks:
                overlap = _iou(track.predicted, box)
                similarity = _class_similarity(track.labels, item.scores)
                if overlap >= self.config.min_iou and (
                    similarity >= self.config.min_class_similarity
                    or overlap >= self.config.relabel_iou
                ):
                    pairs.append(
                        (overlap * (0.5 + 0.5 * similarity), det_index, track.track_id)
                    )
        matches = _greedy(pairs)
        taken = {track_id for track_id, _ in matches.values()}
        pairs = []
        for det_index, item in enumerate(objects):
            if det_index in matches:
                continue
            centre = _centre(_xyxy(item.box))
            size = _diagonal(_xyxy(item.box))
            for track in tracks:
                last_size = _diagonal(_xyxy(track.box))
                if track.track_id in taken or max(
                    size, last_size
                ) > self.config.max_scale_change * max(min(size, last_size), 1.0):
                    continue
                similarity = _class_similarity(track.labels, item.scores)
                distance = min(
                    np.linalg.norm(centre - _centre(_xyxy(track.box))),
                    np.linalg.norm(centre - _centre(track.predicted)),
                ) / max(track.size, 1.0)
                gate = max(
                    self.config.reid_distance,
                    self.config.reid_image_fraction * width / max(track.size, 1.0),
                )
                if similarity >= self.config.min_class_similarity and distance <= gate:
                    pairs.append(
                        (similarity * (1 - distance / gate), det_index, track.track_id)
                    )
        matches.update(_greedy(pairs))
        return matches

    def _create(self, item: Detection, stamp: tuple[str, int, float]) -> str:
        track_id = f"{stamp[0]}:track-{self._next_id:04d}"
        self._next_id += 1
        box = _xyxy(item.box)
        distribution = item.scores
        self._tracks[track_id] = _Track(
            track_id=track_id,
            box=item.box,
            mask=item.mask,
            predicted=box,
            size=_diagonal(box),
            labels=dict(distribution),
            unknown=item.unknown,
            observations=1,
            existence=self.config.initial_existence * item.confidence,
            last_seen=stamp,
        )
        return track_id

    def _hit(
        self,
        track: _Track,
        item: Detection,
        stamp: tuple[str, int, float],
        score: float,
        partial: bool,
    ) -> None:
        config = self.config
        box = _xyxy(item.box)
        if (
            not partial
        ):  # a truncated box has a biased centre, so it would corrupt the velocity
            if not track.last_partial:
                elapsed = stamp[2] - track.last_seen[2]
                measured = (
                    _centre(box) - _centre(_xyxy(track.box)) - track.ego_since_seen
                ) / elapsed
                track.velocity = (
                    measured
                    if track.velocity is None
                    else (
                        config.velocity_smoothing * track.velocity
                        + (1 - config.velocity_smoothing) * measured
                    )
                )
            track.size = max(track.size, _diagonal(box))
        track.predicted = box
        weight = min(track.observations, config.class_memory)
        observed = dict(item.scores)
        track.labels = {
            label: (track.labels.get(label, 0.0) * weight + observed.get(label, 0.0))
            / (weight + 1)
            for label in track.labels.keys() | observed.keys()
        }
        track.unknown = (track.unknown * weight + item.unknown) / (weight + 1)
        track.observations += 1
        track.existence += (1 - track.existence) * config.hit_gain * item.confidence
        track.tracker_confidence = (
            score
            if track.tracker_confidence is None
            else 0.5 * (track.tracker_confidence + score)
        )
        track.box, track.mask, track.last_seen = (
            item.box,
            item.mask,
            stamp,
        )
        track.hits += 1
        track.consecutive_misses = track.vanished_close = 0
        track.ego_since_seen = np.zeros(2)

    def _miss(self, track, objects, det_masks, owner, width, height) -> None:
        config = self.config
        track.misses += 1
        track.consecutive_misses += 1
        inside = _inside_fraction(track.predicted, width, height)
        cover, occluder = self._coverage(
            track.predicted, None, objects, det_masks, owner, width, height
        )
        if (
            occluder is None
            and track.occluder in self._tracks
            and track.occluder not in owner.values()
        ):
            retained = self._tracks[
                track.occluder
            ]  # occluder itself missed: use its prediction
            if retained.predicted[3] >= track.predicted[3]:
                retained_cover = _box_coverage(
                    track.predicted, retained.predicted, width, height
                )
                if retained_cover > cover:
                    cover, occluder = retained_cover, retained.track_id
        area_fraction = _area(_xyxy(track.box)) / (width * height)
        # A clipped track can leave the frame without a detector miss.
        left_frame = _touches_edge(
            track.box, config.edge_margin_px, width, height
        ) and (track.consecutive_misses == 1 or track.state == "out_of_view")
        if inside < config.out_of_view_fraction or left_frame:
            track.state, track.occluder, track.vanished_close = (
                "out_of_view",
                None,
                0,
            )
            track.existence *= config.out_of_view_decay
        elif cover >= config.occlusion_coverage:
            track.state, track.occluder, track.vanished_close = (
                "occluded",
                occluder,
                0,
            )
            track.existence *= config.occluded_decay
        else:
            terminable = sum(
                p
                for label, p in track.labels.items()
                if label in self.terminable_classes
            )
            close = (
                config.collection_area_fraction is not None
                and track.hits >= config.min_hits_to_terminate
                and area_fraction >= config.collection_area_fraction
                and inside >= 0.9
                and terminable > 0.5
            )
            track.vanished_close = track.vanished_close + 1 if close else 0
            if track.vanished_close >= config.termination_misses:
                track.pending_termination = "vanished_in_view_at_close_range"
            track.state, track.occluder = "lost", None
            track.existence *= config.lost_decay

    def _coverage(
        self, box, own_index, objects, det_masks, owner, width, height
    ) -> tuple[float, str | None]:
        x0, y0, x1, y1 = (int(round(v)) for v in _clip(box, width, height))
        if x1 <= x0 or y1 <= y0:
            return 0.0, None
        union = np.zeros((y1 - y0, x1 - x0), bool)
        best, best_owner = 0.0, None
        for index, item in enumerate(objects):
            other = item.box
            if (
                index == own_index or other[3] < box[3]
            ):  # only nearer (lower bottom edge) objects occlude
                continue
            if det_masks[index] is not None:
                region = det_masks[index][y0:y1, x0:x1]
            else:
                region = np.zeros_like(union)
                region[
                    max(int(other[1]) - y0, 0) : max(int(math.ceil(other[3])) - y0, 0),
                    max(int(other[0]) - x0, 0) : max(int(math.ceil(other[2])) - x0, 0),
                ] = True
            share = float(region.mean())
            if share > best:
                best, best_owner = share, owner.get(index)
            union |= region
        return float(union.mean()), best_owner

    def _state(
        self, track, stamp, lifecycle, score, detector_id, confidence, height
    ) -> Track:
        visible = (
            confidence
            if track.state in _SEEN
            else (
                0.0
                if track.state in ("occluded", "out_of_view", "terminated")
                else None
            )
        )
        scores = {
            label: p
            for label, p in sorted(track.labels.items(), key=lambda kv: -kv[1])
            if p > 0
        }
        return Track(
            id=track.track_id,
            box=track.box,
            scores=scores,
            unknown=max(0.0, 1.0 - sum(scores.values())),
            visibility=track.state,
            existence=min(max(track.existence, 0.0), 1.0),
            age=track.age,
            hits=track.hits,
            misses=track.misses,
            last_seen=track.last_seen[1],
            last_seen_time=track.last_seen[2],
            lifecycle=lifecycle,
            detector_id=detector_id,
            confidence=track.tracker_confidence,
            visibility_probability=visible,
            association_confidence=score,
            velocity=(
                None
                if track.velocity is None
                else tuple(float(v) for v in track.velocity)
            ),
            relative_depth=1.0 - track.box[3] / height,
            occluder_id=track.occluder if track.occluder in self._tracks else None,
            termination_reason=(
                track.pending_termination if track.state == "terminated" else None
            ),
            mask=track.mask,
        )


def _greedy(pairs: list[tuple[float, int, str]]) -> dict[int, tuple[str, float]]:
    matches: dict[int, tuple[str, float]] = {}
    used: set[str] = set()
    for score, det_index, track_id in sorted(pairs, key=lambda p: (-p[0], p[1], p[2])):
        if det_index not in matches and track_id not in used:
            matches[det_index] = (track_id, min(score, 1.0))
            used.add(track_id)
    return matches


def _class_similarity(
    labels: dict[str, float], distribution: dict[str, float]
) -> float:
    other = dict(distribution)
    norm = math.sqrt(
        sum(p * p for p in labels.values()) * sum(p * p for p in other.values())
    )
    return (
        1.0
        if norm == 0
        else sum(p * other.get(label, 0.0) for label, p in labels.items()) / norm
    )


def _xyxy(box: tuple[float, float, float, float]) -> np.ndarray:
    return np.asarray(box, dtype=float)


def _centre(box: np.ndarray) -> np.ndarray:
    return (box[:2] + box[2:]) / 2


def _diagonal(box: np.ndarray) -> float:
    return float(np.linalg.norm(box[2:] - box[:2]))


def _area(box: np.ndarray) -> float:
    return max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0)


def _clip(box: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.clip(box, 0, [width, height, width, height])


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = _area(np.concatenate([np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])]))
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def _inside_fraction(box: np.ndarray, width: int, height: int) -> float:
    area = _area(box)
    return _area(_clip(box, width, height)) / area if area > 0 else 0.0


def _box_coverage(box: np.ndarray, cover: np.ndarray, width: int, height: int) -> float:
    clipped = _clip(box, width, height)
    area = _area(clipped)
    inter = _area(
        np.concatenate(
            [np.maximum(clipped[:2], cover[:2]), np.minimum(clipped[2:], cover[2:])]
        )
    )
    return inter / area if area > 0 else 0.0


def _touches_edge(
    box: tuple[float, float, float, float], margin: float, width: int, height: int
) -> bool:
    return (
        box[0] <= margin
        or box[1] <= margin
        or box[2] >= width - margin
        or box[3] >= height - margin
    )
