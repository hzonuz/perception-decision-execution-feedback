"""
Relation calculations: calibrated geometry, temporal evidence, and task heuristics.

Frames of reference. Image relations (`left_of`, `right_of`, `above`, `below`, `overlaps`, `on`,
`occludes`) are egocentric, in the agent's current view, between *visible* nodes only. Metric
relations (`near`, `far`, `adjacent`, `moving_toward`, `moving_away`) use a floor-contact distance:
Animal-AI's camera has zero pitch at `camera_height`, so a box whose bottom edge sits `v - cy` rows
below the horizon rests `z = camera_height * f / (v - cy)` ahead, `x = (u - cx) * z / f` to the side.
Checked on the curriculum captures: median error <= 10% from 5 to 20 units, so every distance
carries +-`depth_relative_error`. It is unknown (and the relation omitted) when the box bottom is
cut by the frame or within `depth_min_rows_below_horizon` of the horizon, and it is wrong for
objects not resting on the floor.

Every relation is emitted only when it holds with probability >= `min_relation_probability`;
nothing is ever asserted false, and a relation whose inputs are unknown is omitted. Probabilities
multiply the endpoints' existence beliefs; heuristic ones also multiply the functional-type belief
(collectable, harmful, barrier, support) derived from the node's class distribution.

The engine is stateful only for temporal relations (distance history, what a node disappeared
behind, when it was last seen) and resets on a new episode.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from perception.types import Frame, Node, Relation, PREDICATES, VISIBLE

GEOMETRY = "geometry"
TRACKER = "tracker"
MEMORY = "temporal_memory"
TASK = "task_rule"


@dataclass(frozen=True, slots=True)
class SceneGraphConfig:
    camera_focal_fraction: float  # focal length / image width (Animal-AI: 107.4 / 256)
    camera_cx_fraction: float
    camera_cy_fraction: float
    camera_height: float
    depth_relative_error: float
    depth_min_rows_below_horizon: float
    lateral_margin_fraction: float
    above_min_horizontal_overlap: float
    overlap_min_iou: float
    near_distance: float
    far_distance: float
    adjacent_max_gap_fraction: float
    adjacent_max_depth_gap: float
    motion_min_speed: float
    motion_window_frames: int
    on_probability: float
    on_vertical_tolerance_fraction: float
    occludes_min_coverage: float
    occludes_probability_tracker: float
    occludes_probability_geometry: float
    likely_occluder_probability_tracker: float
    likely_occluder_probability_geometry: float
    last_seen_behind_probability_tracker: float
    last_seen_behind_probability_geometry: float
    believed_present_min_existence: float
    path_half_width_fraction: float
    path_blocked_probability: float
    danger_between_probability: float
    goal_type: str
    danger_type: str
    barrier_type: str
    support_type: str
    on_subject_types: tuple[
        str, ...
    ]  # what can rest on a support (walls seen above walls are not "on")
    min_known_class_mass: float
    min_relation_probability: float
    relation_ttl_frames: dict[
        str, int
    ]  # frames a relation outlives its last evidence; "default"
    stale_decay: (
        float  # per stale frame; historical facts (last_seen_behind) do not decay
    )
    macro_every_frames: int
    history_length: int

    @classmethod
    def from_json_file(cls, path: str | Path) -> "SceneGraphConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("scene graph configuration must be a JSON object")
        if isinstance(raw.get("on_subject_types"), list):
            raw["on_subject_types"] = tuple(raw["on_subject_types"])
        try:
            config = cls(**raw)
        except TypeError as exc:
            raise ValueError(f"invalid scene graph configuration: {exc}") from exc
        config.validate()
        return config

    def validate(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "relation_ttl_frames":
                predicates = PREDICATES | {"default"}
                if "default" not in value or set(value) - predicates:
                    raise ValueError(
                        f"relation_ttl_frames needs 'default' and only known predicates, got {sorted(value)}"
                    )
                if any(type(v) is not int or v < 0 for v in value.values()):
                    raise ValueError(
                        "relation_ttl_frames values must be non-negative integers"
                    )
            elif item.name == "on_subject_types":
                if (
                    not isinstance(value, list | tuple)
                    or not value
                    or not all(isinstance(v, str) and v for v in value)
                ):
                    raise ValueError(
                        "on_subject_types must be a non-empty list of functional type names"
                    )
            elif item.name.endswith("_type"):
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{item.name} must be a functional type name")
            elif (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{item.name} must be a non-negative finite number")
        probabilities = [
            f.name
            for f in fields(self)
            if f.name.endswith("_probability") or "probability_" in f.name
        ]
        for name in probabilities + [
            "min_known_class_mass",
            "stale_decay",
            "depth_relative_error",
        ]:
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.near_distance >= self.far_distance:
            raise ValueError("near_distance must be below far_distance")
        for name in ("motion_window_frames", "macro_every_frames", "history_length"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")

    def ttl(self, predicate: str) -> int:
        return self.relation_ttl_frames.get(
            predicate, self.relation_ttl_frames["default"]
        )


@dataclass(frozen=True)
class RelationContext:
    frame: Frame
    nodes: tuple[Node, ...]
    tracks: dict

    @property
    def width(self):
        return self.frame.image.shape[1]

    @property
    def height(self):
        return self.frame.image.shape[0]


def _visible(node):
    return node.visibility in VISIBLE


def _memory_only(node):
    return not _visible(node) and node.visibility != "terminated"


def _beliefs(node):
    return {name: (point, *node.bounds[name]) for name, point in node.functions.items()}


def _belief(node, name):
    return node.functions.get(name, 0.0)


def _distance(node):
    if node.distance is None:
        return None
    return (node.distance, *node.bounds["distance"])


def infer(builder, context: RelationContext) -> list[Relation]:
    out: dict[tuple[str, str, str | None], Relation] = {}

    def emit(
        subject,
        predicate,
        p,
        source,
        obj=None,
        value=None,
        evidence=(),
        uncertainty=None,
    ):
        if p < builder.config.min_relation_probability:
            return
        relation = Relation(
            subject,
            predicate,
            obj,
            value,
            min(float(p), 1.0),
            source,
            context.frame.index,
            context.frame.time,
            0,
            tuple(evidence),
            uncertainty,
        )
        key = (subject, predicate, obj)
        if key not in out or out[key].probability < relation.probability:
            out[key] = relation

    visible = [n for n in context.nodes if _visible(n)]
    _pairwise(builder, context, visible, emit)
    _agent_relative(builder, context, visible, emit)
    _occlusion(builder, context, emit)
    _temporal(builder, context, emit)
    _task(builder, context, emit)
    for node in context.nodes:
        builder._was_visible[node.id] = _visible(node)
        if node.last_seen is not None:
            builder._last_seen[node.id] = node.last_seen
    return sorted(
        out.values(),
        key=lambda r: (
            r.predicate,
            r.subject,
            r.target or "",
        ),
    )


def _pairwise(builder, context, visible, emit) -> None:
    c, width = builder.config, context.width
    margin = c.lateral_margin_fraction * width
    for index, a in enumerate(visible):
        for b in visible[index + 1 :]:
            p = a.existence * b.existence
            (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = a.box, b.box
            acx, bcx = (ax0 + ax1) / 2, (bx0 + bx1) / 2
            if acx + margin < bcx:
                emit(a.id, "left_of", p, GEOMETRY, b.id)
                emit(b.id, "right_of", p, GEOMETRY, a.id)
            elif bcx + margin < acx:
                emit(b.id, "left_of", p, GEOMETRY, a.id)
                emit(a.id, "right_of", p, GEOMETRY, b.id)
            overlap_x = min(ax1, bx1) - max(ax0, bx0)
            min_width = min(ax1 - ax0, bx1 - bx0)
            if overlap_x >= c.above_min_horizontal_overlap * min_width:
                tolerance = c.on_vertical_tolerance_fraction * context.height
                if ay1 <= by0 + tolerance:
                    emit(a.id, "above", p, GEOMETRY, b.id)
                    emit(b.id, "below", p, GEOMETRY, a.id)
                elif by1 <= ay0 + tolerance:
                    emit(b.id, "above", p, GEOMETRY, a.id)
                    emit(a.id, "below", p, GEOMETRY, b.id)
            first, second = sorted(
                (a, b), key=lambda n: n.id
            )  # symmetric: emitted once
            iou = _iou(a.box, b.box)
            if iou >= c.overlap_min_iou:
                emit(
                    first.id,
                    "overlaps",
                    p,
                    GEOMETRY,
                    second.id,
                    evidence=(f"iou={iou:.2f}",),
                )
            if a.ground is not None and b.ground is not None:
                lo, hi = _pair_distance_bounds(
                    a.ground, b.ground, c.depth_relative_error
                )
                bounds = (lo, hi)
                emit(
                    first.id,
                    "near",
                    p * _prob_below(c.near_distance, lo, hi),
                    GEOMETRY,
                    second.id,
                    uncertainty=bounds,
                )
                emit(
                    first.id,
                    "far",
                    p * (1 - _prob_below(c.far_distance, lo, hi)),
                    GEOMETRY,
                    second.id,
                    uncertainty=bounds,
                )
                gap = max(bx0 - ax1, ax0 - bx1)
                if (
                    iou < c.overlap_min_iou
                    and gap <= c.adjacent_max_gap_fraction * width
                    and abs(a.ground[1] - b.ground[1]) <= c.adjacent_max_depth_gap
                ):
                    emit(
                        first.id,
                        "adjacent",
                        p,
                        GEOMETRY,
                        second.id,
                        evidence=(f"gap_px={gap:.1f}",),
                    )
            for top, base in ((a, b), (b, a)):
                _on(builder, context, top, base, emit)


def _on(builder, context, top: Node, base: Node, emit) -> None:
    """`top` rests on `base`: its bottom edge sits in the upper band of `base`, it is centred over
    it, sticks out above it, is narrower, and `base` can support things."""
    c = builder.config
    support = _belief(base, c.support_type)
    rests = max((_belief(top, t) or 0.0) for t in c.on_subject_types)
    if not support or rests < 0.5:
        return
    (tx0, ty0, tx1, ty1), (bx0, by0, bx1, by1) = top.box, base.box
    tolerance = c.on_vertical_tolerance_fraction * context.height
    band = max(tolerance, 0.35 * (by1 - by0))
    if (
        bx0 <= (tx0 + tx1) / 2 <= bx1
        and by0 - tolerance <= ty1 <= by0 + band
        and ty0 < by0
        and tx1 - tx0 < bx1 - bx0
    ):
        p = c.on_probability * support * top.existence * base.existence
        emit(
            top.id,
            "on",
            p,
            TASK,
            base.id,
            evidence=("bottom_on_top_edge",),
        )
        emit(
            base.id,
            "supports",
            p,
            TASK,
            top.id,
            evidence=("bottom_on_top_edge",),
        )


def _agent_relative(builder, context, visible, emit) -> None:
    c, agent, t = builder.config, "agent", context.frame.time
    for node in visible:
        if _distance(node) is None:
            continue
        estimate, lo, hi = _distance(node)
        bounds = (lo, hi)
        emit(
            node.id,
            "near",
            node.existence * _prob_below(c.near_distance, lo, hi),
            GEOMETRY,
            agent,
            uncertainty=bounds,
        )
        emit(
            node.id,
            "far",
            node.existence * (1 - _prob_below(c.far_distance, lo, hi)),
            GEOMETRY,
            agent,
            uncertainty=bounds,
        )
        history = builder._distances.setdefault(
            node.id, deque(maxlen=c.motion_window_frames + 1)
        )
        history.append((t, estimate))
        if len(history) > c.motion_window_frames:
            (t0, d0), (t1, d1) = history[0], history[-1]
            rate = (d1 - d0) / (t1 - t0) if t1 > t0 else 0.0
            evidence = (f"range_rate={rate:.2f}/s",)
            if rate <= -c.motion_min_speed:
                emit(
                    node.id,
                    "moving_toward",
                    node.existence,
                    GEOMETRY,
                    agent,
                    evidence=evidence,
                )
            elif rate >= c.motion_min_speed:
                emit(
                    node.id,
                    "moving_away",
                    node.existence,
                    GEOMETRY,
                    agent,
                    evidence=evidence,
                )
    for node in context.nodes:
        if not _visible(node) or _distance(node) is None:
            builder._distances.pop(node.id, None)  # a gap breaks the motion window


def _occlusion(builder, context, emit) -> None:
    c = builder.config
    by_id = {n.id: n for n in context.nodes}
    for node in context.nodes:
        occluder = context.tracks[node.id].occluder_id
        if occluder is not None and occluder in by_id:
            p = node.existence * by_id[occluder].existence
            emit(
                occluder,
                "occludes",
                c.occludes_probability_tracker * p,
                TRACKER,
                node.id,
                evidence=("tracker_occluder",),
            )
            if _memory_only(node):
                emit(
                    node.id,
                    "likely_occluder",
                    c.likely_occluder_probability_tracker * p,
                    TRACKER,
                    occluder,
                    evidence=("tracker_occluder",),
                )
        front, coverage = _front_cover(builder, node, context.nodes)
        if front is None or coverage < c.occludes_min_coverage:
            continue
        p = node.existence * front.existence
        evidence = (f"coverage={coverage:.2f}",)
        if _visible(node):
            emit(
                front.id,
                "occludes",
                c.occludes_probability_geometry * p,
                GEOMETRY,
                node.id,
                evidence=evidence,
            )
        elif _memory_only(node) and node.visibility != "out_of_view":
            emit(
                node.id,
                "likely_occluder",
                c.likely_occluder_probability_geometry * p,
                GEOMETRY,
                front.id,
                evidence=evidence,
            )


def _front_cover(builder, node: Node, nodes) -> tuple[Node | None, float]:
    """The visible node nearer than `node` (lower bottom edge) that covers most of its box."""
    best, best_cover = None, 0.0
    area = _area(node.box)
    for other in nodes:
        if (
            other is node
            or not _visible(other)
            or other.box[3] <= node.box[3]
            or area <= 0
        ):
            continue
        cover = _intersection(node.box, other.box) / area
        if cover > best_cover:
            best, best_cover = other, cover
    return best, best_cover


def _temporal(builder, context, emit) -> None:
    c = builder.config
    for node in context.nodes:
        state, last_seen = node.visibility, node.last_seen
        if (
            context.tracks[node.id].lifecycle == "reappeared"
            and node.id in builder._last_seen
        ):
            gap = context.frame.index - builder._last_seen[node.id]
            emit(
                node.id,
                "reappeared_after",
                node.existence,
                MEMORY,
                value=gap,
                evidence=(f"unseen_frames={gap}",),
            )
        if not _memory_only(node) or last_seen is None:
            continue
        emit(
            node.id,
            "previously_visible",
            node.existence,
            MEMORY,
            value=last_seen,
        )
        if node.existence >= c.believed_present_min_existence:
            emit(
                node.id,
                "believed_present",
                node.existence,
                MEMORY,
                value=state,
            )
        # It just vanished *in view* (not by leaving the frame or a blackout): what was in front?
        if builder._was_visible.get(node.id) and state in (
            "occluded",
            "lost",
        ):
            occluder = context.tracks[node.id].occluder_id
            by_id = {n.id: n for n in context.nodes}
            if occluder in by_id:
                p = (
                    c.last_seen_behind_probability_tracker
                    * node.existence
                    * by_id[occluder].existence
                )
                emit(
                    node.id,
                    "last_seen_behind",
                    p,
                    MEMORY,
                    occluder,
                    evidence=("tracker_occluder",),
                )
            else:
                front, coverage = _front_cover(builder, node, context.nodes)
                if front is not None and coverage >= c.occludes_min_coverage:
                    p = (
                        c.last_seen_behind_probability_geometry
                        * node.existence
                        * front.existence
                    )
                    emit(
                        node.id,
                        "last_seen_behind",
                        p,
                        MEMORY,
                        front.id,
                        evidence=(f"coverage={coverage:.2f}",),
                    )


def _task(builder, context, emit) -> None:
    c, width, height = builder.config, context.width, context.height
    goals = []
    for node in context.nodes:
        if node.visibility == "terminated":
            continue
        collectable, harmful = _beliefs(node).get(c.goal_type), _beliefs(node).get(
            c.danger_type, (0.0, 0.0, 0.0)
        )
        if collectable is None or collectable[0] is None or harmful[0] is None:
            continue
        q = (
            collectable[0] * (1 - harmful[0]) * node.existence
        )  # a rewarding goal that exists
        bounds = (
            collectable[1] * (1 - harmful[2]) * node.existence,
            collectable[2] * (1 - harmful[1]) * node.existence,
        )
        if q > 0:
            goals.append((node, q, bounds))
    start = np.array(
        [width / 2, float(height)]
    )  # the agent stands at the bottom centre of its view
    half = c.path_half_width_fraction * width
    for goal, q, (q_lo, q_hi) in goals:
        if goal.visibility == "out_of_view":
            continue
        end = np.array([(goal.box[0] + goal.box[2]) / 2, goal.box[3]])
        for other in context.nodes:
            if other is goal or not _visible(other) or other.box[3] <= goal.box[3]:
                continue  # only things nearer than the goal can be in the way
            if not _segment_hits_box(start, end, other.box, half):
                continue
            for predicate, kind, base in (
                ("danger_between", c.danger_type, c.danger_between_probability),
                ("path_blocked_by", c.barrier_type, c.path_blocked_probability),
            ):
                point, lo, hi = _beliefs(other).get(kind, (0.0, 0.0, 0.0))
                if point:
                    k = base * other.existence
                    emit(
                        goal.id,
                        predicate,
                        k * q * point,
                        TASK,
                        other.id,
                        evidence=("on_straight_path",),
                        uncertainty=(k * q_lo * lo, min(1.0, k * q_hi * hi)),
                    )
    margin = c.lateral_margin_fraction * width
    left = [
        q
        for node, q, _ in goals
        if (node.box[0] + node.box[2]) / 2 < width / 2 - margin
    ]
    right = [
        q
        for node, q, _ in goals
        if (node.box[0] + node.box[2]) / 2 > width / 2 + margin
    ]
    if left or right:
        p_left, p_right = _p_more(left, right)
        evidence = (
            f"expected_left={sum(left):.2f}",
            f"expected_right={sum(right):.2f}",
            "includes_memory_only",
        )
        emit(
            "agent",
            "more_goals_left",
            p_left,
            TASK,
            value=round(sum(left), 3),
            evidence=evidence,
        )
        emit(
            "agent",
            "more_goals_right",
            p_right,
            TASK,
            value=round(sum(right), 3),
            evidence=evidence,
        )


def ground_position(
    box: np.ndarray, width: int, height: int, config: SceneGraphConfig
) -> tuple[float, float] | None:
    f = config.camera_focal_fraction * width
    cx, cy = config.camera_cx_fraction * width, config.camera_cy_fraction * height
    rows = box[3] - cy
    if box[3] >= height - 1 or rows < config.depth_min_rows_below_horizon:
        return None  # bottom edge not visible, or at the horizon: distance unknown
    z = config.camera_height * f / rows
    return (((box[0] + box[2]) / 2 - cx) * z / f, z)


def _p_more(left: list[float], right: list[float]) -> tuple[float, float]:
    """P(#left > #right), P(#right > #left) for independent Bernoulli goals (exact convolution)."""
    offset = len(right)
    dist = np.zeros(len(left) + len(right) + 1)
    dist[offset] = 1.0
    for q in left:
        dist = dist * (1 - q) + np.roll(dist, 1) * q
    for q in right:
        dist = dist * (1 - q) + np.roll(dist, -1) * q
    return float(dist[offset + 1 :].sum()), float(dist[:offset].sum())


def _prob_below(threshold: float, lo: float, hi: float) -> float:
    """P(d < threshold) with d uniform on [lo, hi]."""
    if hi <= lo:
        return 1.0 if lo < threshold else 0.0
    return min(max((threshold - lo) / (hi - lo), 0.0), 1.0)


def _pair_distance_bounds(a, b, error: float) -> tuple[float, float]:
    candidates = [
        math.dist((a[0] * sa, a[1] * sa), (b[0] * sb, b[1] * sb))
        for sa in (1 - error, 1 + error)
        for sb in (1 - error, 1 + error)
    ]
    return min(candidates), max(candidates)


def _segment_hits_box(
    start: np.ndarray, end: np.ndarray, box: np.ndarray, half_width: float
) -> bool:
    x0, y0, x1, y1 = box[0] - half_width, box[1], box[2] + half_width, box[3]
    for t in np.linspace(0.0, 1.0, 33):
        x, y = start + t * (end - start)
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False


def _area(box: np.ndarray) -> float:
    return max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0)


def _intersection(a: np.ndarray, b: np.ndarray) -> float:
    return max(min(a[2], b[2]) - max(a[0], b[0]), 0.0) * max(
        min(a[3], b[3]) - max(a[1], b[1]), 0.0
    )


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = _intersection(a, b)
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0
