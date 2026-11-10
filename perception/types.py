"""The runtime's data: pixels, detections, tracks, and scene graphs.

Boxes are original-image xyxy pixels; vectors are tuples. None means unmeasured.
Class scores retain unassigned probability as `unknown`, never as a guessed class.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

VISIBLE = ("visible", "partially_visible")


def probability(value, name="probability"):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{name} must be a finite probability")


def validate_scores(scores, unknown):
    for p in scores.values():
        probability(p)
    probability(unknown, "unknown")
    if any(not isinstance(k, str) or not k for k in scores) or not math.isclose(
        sum(scores.values()) + unknown, 1, abs_tol=1e-6
    ):
        raise ValueError("class scores plus unknown must sum to one")


def validate_box(box):
    if (
        len(box) != 4
        or not all(math.isfinite(v) for v in box)
        or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])
    ):
        raise ValueError("box must be finite nonempty xyxy pixels")


@dataclass(frozen=True)
class Agent:
    position: tuple[float, float, float] | None = None
    velocity: tuple[float, float, float] | None = None
    action: tuple[int | None, int | None] | None = None
    health: float | None = None

    def __post_init__(self):
        for vector in (self.position, self.velocity):
            if vector is not None and (
                len(vector) != 3 or not all(math.isfinite(v) for v in vector)
            ):
                raise ValueError("agent vectors must contain three finite numbers")
        if self.action is not None and (
            len(self.action) != 2
            or any(
                v is not None and (type(v) is not int or v not in (0, 1, 2))
                for v in self.action
            )
        ):
            raise ValueError("agent actions must contain two discrete action values")
        if self.health is not None and not math.isfinite(self.health):
            raise ValueError("health must be finite")


@dataclass(frozen=True)
class Frame:
    episode: str
    index: int
    time: float
    image: np.ndarray = field(repr=False, compare=False)
    agent: Agent | None = None

    def __post_init__(self):
        if (
            not self.episode
            or type(self.index) is not int
            or self.index < 0
            or not math.isfinite(self.time)
            or self.time < 0
        ):
            raise ValueError(
                "frame needs an episode, nonnegative index, and finite time"
            )
        if (
            self.image.ndim != 3
            or self.image.shape[2] != 3
            or self.image.dtype != np.uint8
            or min(self.image.shape[:2]) < 1
        ):
            raise ValueError("image must be nonempty H x W x 3 uint8 RGB")


@dataclass(frozen=True)
class Detection:
    id: str
    box: tuple[float, float, float, float]
    scores: dict[str, float]
    unknown: float
    confidence: float
    mask: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if not self.id:
            raise ValueError("detection needs an ID")
        validate_box(self.box)
        validate_scores(self.scores, self.unknown)
        probability(self.confidence, "confidence")
        if self.mask is not None and (
            self.mask.ndim != 2 or self.mask.dtype != np.bool_
        ):
            raise ValueError("mask must be a two-dimensional boolean array")


@dataclass(frozen=True)
class Track:
    id: str
    box: tuple[float, float, float, float]
    scores: dict[str, float]
    unknown: float
    visibility: str
    existence: float
    age: int
    hits: int
    misses: int
    last_seen: int
    last_seen_time: float
    lifecycle: str
    detector_id: str | None = None
    confidence: float | None = None
    visibility_probability: float | None = None
    association_confidence: float | None = None
    velocity: tuple[float, float] | None = None
    relative_depth: float | None = None
    occluder_id: str | None = None
    termination_reason: str | None = None
    mask: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        validate_box(self.box)
        validate_scores(self.scores, self.unknown)
        probability(self.existence, "existence")
        for p in (
            self.confidence,
            self.visibility_probability,
            self.association_confidence,
        ):
            if p is not None:
                probability(p)
        if (
            not self.id
            or self.occluder_id == self.id
            or any(
                type(v) is not int or v < 0
                for v in (self.age, self.hits, self.misses, self.last_seen)
            )
            or self.hits + self.misses > self.age
        ):
            raise ValueError("invalid track identity or counts")
        if self.visibility not in (
            *VISIBLE,
            "occluded",
            "out_of_view",
            "unobservable",
            "lost",
            "terminated",
        ):
            raise ValueError("invalid visibility state")
        if (self.visibility == "terminated") != (
            self.termination_reason is not None
        ) or (self.visibility == "terminated" and self.existence != 0):
            raise ValueError("terminated tracks need a reason and zero existence")
        if not math.isfinite(self.last_seen_time) or self.last_seen_time < 0:
            raise ValueError("last_seen_time must be nonnegative and finite")
        if self.lifecycle not in (
            "created",
            "updated",
            "missed",
            "reappeared",
            "archived",
            "terminated",
        ):
            raise ValueError("invalid track lifecycle")


@dataclass(frozen=True)
class Node:
    id: str
    scores: dict[str, float]
    unknown: float
    functions: dict[str, float | None]
    box: tuple[float, float, float, float]
    visibility: str
    existence: float
    confidence: float
    source: str
    last_seen: int
    last_seen_time: float
    age: int
    detector_id: str | None = None
    bearing: float | None = None
    distance: float | None = None
    ground: tuple[float, float] | None = None
    velocity: tuple[float, float] | None = None
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class Relation:
    subject: str
    predicate: str
    target: str | None
    value: str | int | float | bool | None
    probability: float
    source: str
    frame: int
    time: float
    age: int = 0
    evidence: tuple[str, ...] = ()
    bounds: tuple[float, float] | None = None

    def __post_init__(self):
        probability(self.probability)
        if not self.subject or (self.target is None) == (self.value is None):
            raise ValueError("relation needs a subject and exactly one target or value")
        if type(self.age) is not int or self.age < 0:
            raise ValueError("relation age must be nonnegative")
        if self.predicate not in PREDICATES or self.source not in (
            "geometry",
            "tracker",
            "temporal_memory",
            "task_rule",
        ):
            raise ValueError("invalid runtime relation predicate or source")
        if (
            type(self.frame) is not int
            or self.frame < 0
            or not math.isfinite(self.time)
            or self.time < 0
        ):
            raise ValueError("invalid relation evidence time")


@dataclass(frozen=True)
class Graph:
    episode: str
    index: int
    time: float
    agent: Agent | None
    nodes: tuple[Node, ...]
    relations: tuple[Relation, ...]
    macro_step: bool = False

    def __post_init__(self):
        if (
            not self.episode
            or type(self.index) is not int
            or self.index < 0
            or not math.isfinite(self.time)
            or self.time < 0
        ):
            raise ValueError("invalid graph episode or time")
        ids = ["agent", *(n.id for n in self.nodes)]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate graph node IDs")
        for edge in self.relations:
            if edge.subject not in ids or (
                edge.target is not None and edge.target not in ids
            ):
                raise ValueError("relation references a missing graph node")
            if edge.frame > self.index or edge.time > self.time:
                raise ValueError("relation evidence cannot be in the future")
        for n in self.nodes:
            validate_box(n.box)
            validate_scores(n.scores, n.unknown)
            probability(n.existence)
            probability(n.confidence)
            for p in n.functions.values():
                if p is not None:
                    probability(p)
            if n.last_seen > self.index:
                raise ValueError("last_seen cannot be in the future")
            if n.source not in ("tracker", "temporal_memory"):
                raise ValueError("invalid runtime node source")
            if n.visibility not in (
                *VISIBLE,
                "occluded",
                "out_of_view",
                "unobservable",
                "lost",
                "terminated",
            ):
                raise ValueError("invalid node visibility")
            if (
                not math.isfinite(n.last_seen_time)
                or not 0 <= n.last_seen_time <= self.time
            ):
                raise ValueError("invalid node last-seen time")
            for bounds in n.bounds.values():
                if (
                    len(bounds) != 2
                    or not all(math.isfinite(v) for v in bounds)
                    or bounds[0] > bounds[1]
                ):
                    raise ValueError("invalid node uncertainty bounds")


PREDICATES = frozenset(
    [
        "left_of",
        "right_of",
        "above",
        "below",
        "near",
        "far",
        "overlaps",
        "adjacent",
        "in_front_of",
        "behind",
        "on",
        "supports",
        "occludes",
        "same_track",
        "moving_toward",
        "moving_away",
        "previously_visible",
        "disappeared_after",
        "last_seen_behind",
        "believed_present",
        "reappeared_after",
        "goal_on_platform",
        "danger_between",
        "path_blocked_by",
        "likely_occluder",
        "more_goals_left",
        "more_goals_right",
        "safe_to_interact",
        "likely_reachable",
    ]
)
