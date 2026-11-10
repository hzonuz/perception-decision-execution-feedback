"""Data records for the existing Unity capture/oracle file formats only."""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from pathlib import PurePosixPath
import math

ContractValidationError = ValueError
SCHEMA_VERSION = "1.0.0"
JsonScalar = str | int | float | bool | None


class SourceType(str, Enum):
    CONFIGURATION = "configuration"
    SENSOR = "sensor"
    PROPRIOCEPTION = "proprioception"
    DETECTOR = "detector"
    TRACKER = "tracker"
    TEMPORAL_MEMORY = "temporal_memory"
    GEOMETRY = "geometry"
    LEARNED_RELATION_MODEL = "learned_relation_model"
    TASK_RULE = "task_rule"
    SIMULATOR_ORACLE = "simulator_oracle"


class MemoryState(str, Enum):
    TENTATIVE = "tentative"
    VISIBLE = "visible"
    PARTIALLY_VISIBLE = "partially_visible"
    OCCLUDED = "occluded"
    OUT_OF_VIEW = "out_of_view"
    UNOBSERVABLE = "unobservable"
    BELIEVED_PRESENT = "believed_present"
    TERMINATED = "terminated"
    LOST = "lost"  # observable, in view, unexplained miss: unlike TERMINATED, no evidence of absence


@dataclass(frozen=True, slots=True)
class FrameStamp:
    episode_id: str
    frame_index: int
    timestamp_seconds: float

    def __post_init__(self) -> None:
        _require_nonempty(self.episode_id, "episode_id")
        _require_nonnegative_int(self.frame_index, "frame_index")
        _require_nonnegative_finite(self.timestamp_seconds, "timestamp_seconds")


@dataclass(frozen=True, slots=True)
class SourceMetadata:
    source: SourceType
    producer: str
    producer_version: str | None = None
    privileged: bool = False
    configuration_id: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty(self.producer, "producer")
        if self.source is SourceType.SIMULATOR_ORACLE and not self.privileged:
            raise ContractValidationError(
                "simulator_oracle sources must be marked privileged"
            )
        if self.privileged and self.source is not SourceType.SIMULATOR_ORACLE:
            raise ContractValidationError(
                "only simulator_oracle sources may be privileged"
            )


@dataclass(frozen=True, slots=True)
class Uncertainty:
    standard_deviation: float | None = None
    entropy: float | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None
    calibration_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("standard_deviation", "entropy"):
            value = getattr(self, name)
            if value is not None:
                _require_nonnegative_finite(value, name)
        if self.lower_bound is not None:
            _require_finite(self.lower_bound, "lower_bound")
        if self.upper_bound is not None:
            _require_finite(self.upper_bound, "upper_bound")
        if (
            self.lower_bound is not None
            and self.upper_bound is not None
            and self.lower_bound > self.upper_bound
        ):
            raise ContractValidationError("lower_bound must not exceed upper_bound")


@dataclass(frozen=True, slots=True)
class ProbabilityEntry:
    label: str
    probability: float

    def __post_init__(self) -> None:
        _require_nonempty(self.label, "label")
        _require_probability(self.probability, "probability")


@dataclass(frozen=True, slots=True)
class CategoricalDistribution:
    entries: tuple[ProbabilityEntry, ...]
    unknown_probability: float

    def __post_init__(self) -> None:
        _require_probability(self.unknown_probability, "unknown_probability")
        labels = [entry.label for entry in self.entries]
        if len(labels) != len(set(labels)):
            raise ContractValidationError("distribution labels must be unique")
        total = self.unknown_probability + sum(
            entry.probability for entry in self.entries
        )
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ContractValidationError(
                f"distribution probabilities must sum to 1, got {total}"
            )

    @classmethod
    def unknown(cls) -> "CategoricalDistribution":
        return cls(entries=(), unknown_probability=1.0)

    @classmethod
    def certain(cls, label: str) -> "CategoricalDistribution":
        return cls(
            entries=(ProbabilityEntry(label=label, probability=1.0),),
            unknown_probability=0.0,
        )


@dataclass(frozen=True, slots=True)
class BernoulliBelief:
    """A probability of true; ``None`` explicitly means unknown."""

    probability: float | None
    source: SourceMetadata
    uncertainty: Uncertainty | None = None

    def __post_init__(self) -> None:
        if self.probability is not None:
            _require_probability(self.probability, "probability")


@dataclass(frozen=True, slots=True)
class NamedBelief:
    name: str
    belief: BernoulliBelief

    def __post_init__(self) -> None:
        _require_nonempty(self.name, "name")


@dataclass(frozen=True, slots=True)
class AttributeValue:
    name: str
    value: JsonScalar
    confidence: float | None
    source: SourceMetadata

    def __post_init__(self) -> None:
        _require_nonempty(self.name, "name")
        if self.confidence is not None:
            _require_probability(self.confidence, "confidence")
        if isinstance(self.value, float):
            _require_finite(self.value, "value")


def _require_nonempty(value: str, name: str) -> None:
    if not value or not value.strip():
        raise ContractValidationError(f"{name} must be non-empty")


def _require_finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ContractValidationError(f"{name} must be finite")


def _require_nonnegative_finite(value: float, name: str) -> None:
    _require_finite(value, name)
    if value < 0:
        raise ContractValidationError(f"{name} must be non-negative")


def _require_nonnegative_int(value: int, name: str) -> None:
    if value < 0:
        raise ContractValidationError(f"{name} must be non-negative")


def _require_probability(value: float, name: str) -> None:
    _require_finite(value, name)
    if not 0.0 <= value <= 1.0:
        raise ContractValidationError(f"{name} must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class Vector3:
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        _require_finite(self.x, "x")
        _require_finite(self.y, "y")
        _require_finite(self.z, "z")


@dataclass(frozen=True, slots=True)
class Quaternion:
    x: float
    y: float
    z: float
    w: float

    def __post_init__(self) -> None:
        _require_finite(self.x, "x")
        _require_finite(self.y, "y")
        _require_finite(self.z, "z")
        _require_finite(self.w, "w")
        norm_squared = self.x**2 + self.y**2 + self.z**2 + self.w**2
        if norm_squared <= 1e-12:
            raise ContractValidationError("quaternion must have non-zero norm")


@dataclass(frozen=True, slots=True)
class NormalizedPoint:
    x: float
    y: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.x <= 1.0 or not 0.0 <= self.y <= 1.0:
            raise ContractValidationError(
                "normalized point coordinates must be in [0, 1]"
            )


@dataclass(frozen=True, slots=True)
class BoundingBox2D:
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    image_width: int
    image_height: int

    def __post_init__(self) -> None:
        if self.image_width <= 0 or self.image_height <= 0:
            raise ContractValidationError("image dimensions must be positive")
        for name in ("x_min", "y_min", "x_max", "y_max"):
            _require_finite(getattr(self, name), name)
        if not 0 <= self.x_min < self.x_max <= self.image_width:
            raise ContractValidationError(
                "horizontal box coordinates are outside the image"
            )
        if not 0 <= self.y_min < self.y_max <= self.image_height:
            raise ContractValidationError(
                "vertical box coordinates are outside the image"
            )


class ImageEncoding(str, Enum):
    PNG = "png"
    JPEG = "jpeg"


@dataclass(frozen=True, slots=True)
class ImageReference:
    path: str
    width: int
    height: int
    encoding: ImageEncoding
    sha256: str | None = None

    def __post_init__(self) -> None:
        _require_relative_path(self.path, "path")
        if self.width <= 0 or self.height <= 0:
            raise ContractValidationError("image dimensions must be positive")
        if self.sha256 is not None:
            if len(self.sha256) != 64 or any(
                ch not in "0123456789abcdef" for ch in self.sha256
            ):
                raise ContractValidationError(
                    "sha256 must be 64 lowercase hexadecimal characters"
                )


class MaskEncoding(str, Enum):
    PNG = "png"
    POLYGON = "polygon"
    COCO_RLE = "coco_rle"


@dataclass(frozen=True, slots=True)
class MaskReference:
    path: str
    encoding: MaskEncoding
    width: int
    height: int
    instance_value: int | None = None

    def __post_init__(self) -> None:
        _require_relative_path(self.path, "path")
        if self.width <= 0 or self.height <= 0:
            raise ContractValidationError("mask dimensions must be positive")
        if self.instance_value is not None and self.instance_value <= 0:
            raise ContractValidationError("instance_value must be positive")


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    near_clip: float | None = None
    far_clip: float | None = None

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ContractValidationError("camera dimensions must be positive")
        for name in ("fx", "fy", "cx", "cy"):
            _require_finite(getattr(self, name), name)
        if self.fx <= 0 or self.fy <= 0:
            raise ContractValidationError("camera focal lengths must be positive")
        if self.near_clip is not None:
            _require_nonnegative_finite(self.near_clip, "near_clip")
        if self.far_clip is not None:
            _require_nonnegative_finite(self.far_clip, "far_clip")
        if (
            self.near_clip is not None
            and self.far_clip is not None
            and self.near_clip >= self.far_clip
        ):
            raise ContractValidationError("near_clip must be less than far_clip")


@dataclass(frozen=True, slots=True)
class CameraExtrinsics:
    world_position: Vector3
    world_rotation: Quaternion


@dataclass(frozen=True, slots=True)
class CameraCalibration:
    camera_id: str
    intrinsics: CameraIntrinsics | None
    extrinsics: CameraExtrinsics | None

    def __post_init__(self) -> None:
        _require_nonempty(self.camera_id, "camera_id")


def _require_relative_path(value: str, name: str) -> None:
    _require_nonempty(value, name)
    normalized = value.replace("\\", "/")
    if (
        normalized.startswith("/")
        or normalized.startswith("../")
        or "/../" in normalized
    ):
        raise ContractValidationError(f"{name} must be a dataset-relative path")


@dataclass(frozen=True, slots=True)
class PrimitiveAction:
    forward: int | None
    rotate: int | None
    name: str | None = None

    def __post_init__(self) -> None:
        # Verified TrainingAgent action branches are 0, 1, and 2.
        for field_name in ("forward", "rotate"):
            value = getattr(self, field_name)
            if value is not None and value not in (0, 1, 2):
                raise ContractValidationError(
                    f"{field_name} action must be 0, 1, 2, or unknown"
                )


@dataclass(frozen=True, slots=True)
class AgentState:
    node_id: str
    world_position: Vector3 | None
    world_rotation: Quaternion | None
    velocity: Vector3 | None
    recent_action: PrimitiveAction | None
    health: float | None
    current_option: str | None = None
    option_status: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty(self.node_id, "node_id")
        if self.health is not None:
            _require_finite(self.health, "health")


class LifecycleEventType(str, Enum):
    SPAWNED = "spawned"
    ENABLED = "enabled"
    DISABLED = "disabled"
    DESTROYED = "destroyed"
    TERMINATED = "terminated"


@dataclass(frozen=True, slots=True)
class LifecycleEvent:
    instance_id: str
    event: LifecycleEventType
    stamp: FrameStamp
    reason: str | None
    source: SourceMetadata

    def __post_init__(self) -> None:
        _require_nonempty(self.instance_id, "instance_id")
        _require_oracle_source(self.source)


@dataclass(frozen=True, slots=True)
class ContactEvent:
    subject_instance_id: str
    object_instance_id: str
    stamp: FrameStamp
    impulse: float | None
    contact_point: Vector3 | None
    source: SourceMetadata

    def __post_init__(self) -> None:
        _require_nonempty(self.subject_instance_id, "subject_instance_id")
        _require_nonempty(self.object_instance_id, "object_instance_id")
        if self.subject_instance_id == self.object_instance_id:
            raise ContractValidationError("contact endpoints must differ")
        if self.impulse is not None:
            _require_nonnegative_finite(self.impulse, "impulse")
        _require_oracle_source(self.source)


@dataclass(frozen=True, slots=True)
class ObjectAnnotation:
    instance_id: str
    exact_simulator_class: str
    semantic_distribution: CategoricalDistribution
    functional_types: tuple[NamedBelief, ...]
    world_position: Vector3
    world_rotation: Quaternion
    dimensions: Vector3
    velocity: Vector3 | None
    bounding_box: BoundingBox2D | None
    instance_mask: MaskReference | None
    relative_depth: float | None
    visibility_fraction: float | None
    occlusion_fraction: float | None
    attributes: tuple[AttributeValue, ...]
    source: SourceMetadata

    def __post_init__(self) -> None:
        _require_nonempty(self.instance_id, "instance_id")
        _require_nonempty(self.exact_simulator_class, "exact_simulator_class")
        if min(self.dimensions.x, self.dimensions.y, self.dimensions.z) < 0:
            raise ContractValidationError("object dimensions must be non-negative")
        if self.relative_depth is not None:
            _require_nonnegative_finite(self.relative_depth, "relative_depth")
        if self.visibility_fraction is not None:
            _require_probability(self.visibility_fraction, "visibility_fraction")
        if self.occlusion_fraction is not None:
            _require_probability(self.occlusion_fraction, "occlusion_fraction")
        names = [item.name for item in self.functional_types]
        if len(names) != len(set(names)):
            raise ContractValidationError("functional type names must be unique")
        _require_oracle_source(self.source)


@dataclass(frozen=True, slots=True)
class CaptureFrame:
    schema_version: str
    episode_id: str
    arena_id: str
    random_seed: int | None
    stamp: FrameStamp
    rgb: ImageReference
    camera: CameraCalibration | None
    agent: AgentState
    objects: tuple[ObjectAnnotation, ...]
    lifecycle_events: tuple[LifecycleEvent, ...]
    contact_events: tuple[ContactEvent, ...]
    source: SourceMetadata

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractValidationError(
                f"unsupported schema_version {self.schema_version!r}"
            )
        _require_nonempty(self.episode_id, "episode_id")
        _require_nonempty(self.arena_id, "arena_id")
        if self.stamp.episode_id != self.episode_id:
            raise ContractValidationError(
                "stamp episode_id must match frame episode_id"
            )
        ids = [item.instance_id for item in self.objects]
        if len(ids) != len(set(ids)):
            raise ContractValidationError(
                "object instance IDs must be unique within a frame"
            )
        for item in self.objects:
            box = item.bounding_box
            if box is not None and (
                box.image_width != self.rgb.width or box.image_height != self.rgb.height
            ):
                raise ContractValidationError(
                    "object box dimensions must match the RGB image"
                )
            mask = item.instance_mask
            if mask is not None and (
                mask.width != self.rgb.width or mask.height != self.rgb.height
            ):
                raise ContractValidationError(
                    "object mask dimensions must match the RGB image"
                )
        for event in (*self.lifecycle_events, *self.contact_events):
            if event.stamp.episode_id != self.episode_id:
                raise ContractValidationError(
                    "event episode_id must match frame episode_id"
                )
        _require_oracle_source(self.source)


def _require_oracle_source(source: SourceMetadata) -> None:
    if source.source is not SourceType.SIMULATOR_ORACLE or not source.privileged:
        raise ContractValidationError(
            "capture records require a privileged simulator_oracle source"
        )


class RelationPredicate(str, Enum):
    LEFT_OF = "left_of"
    RIGHT_OF = "right_of"
    ABOVE = "above"
    BELOW = "below"
    NEAR = "near"
    FAR = "far"
    OVERLAPS = "overlaps"
    ADJACENT = "adjacent"
    IN_FRONT_OF = "in_front_of"
    BEHIND = "behind"
    ON = "on"
    SUPPORTS = "supports"
    OCCLUDES = "occludes"
    SAME_TRACK = "same_track"
    MOVING_TOWARD = "moving_toward"
    MOVING_AWAY = "moving_away"
    PREVIOUSLY_VISIBLE = "previously_visible"
    DISAPPEARED_AFTER = "disappeared_after"
    LAST_SEEN_BEHIND = "last_seen_behind"
    BELIEVED_PRESENT = "believed_present"
    REAPPEARED_AFTER = "reappeared_after"
    GOAL_ON_PLATFORM = "goal_on_platform"
    DANGER_BETWEEN = "danger_between"
    PATH_BLOCKED_BY = "path_blocked_by"
    LIKELY_OCCLUDER = "likely_occluder"
    MORE_GOALS_LEFT = "more_goals_left"
    MORE_GOALS_RIGHT = "more_goals_right"
    SAFE_TO_INTERACT = "safe_to_interact"
    LIKELY_REACHABLE = "likely_reachable"


ALLOWED_RELATION_SOURCES = frozenset(
    {
        SourceType.GEOMETRY,
        SourceType.DETECTOR,
        SourceType.TRACKER,
        SourceType.TEMPORAL_MEMORY,
        SourceType.LEARNED_RELATION_MODEL,
        SourceType.TASK_RULE,
        SourceType.SIMULATOR_ORACLE,
    }
)


@dataclass(frozen=True, slots=True)
class Relation:
    subject_node_id: str
    predicate: RelationPredicate
    object_node_id: str | None
    symbolic_value: JsonScalar
    probability: float
    source: SourceMetadata
    stamp: FrameStamp
    age_frames: int
    evidence: tuple[str, ...] = ()
    uncertainty: Uncertainty | None = None

    def __post_init__(self) -> None:
        _require_nonempty(self.subject_node_id, "subject_node_id")
        if (self.object_node_id is None) == (self.symbolic_value is None):
            raise ContractValidationError(
                "relation must have exactly one object_node_id or non-null symbolic_value"
            )
        if self.object_node_id is not None:
            _require_nonempty(self.object_node_id, "object_node_id")
        _require_probability(self.probability, "probability")
        _require_nonnegative_int(self.age_frames, "age_frames")
        if self.source.source not in ALLOWED_RELATION_SOURCES:
            raise ContractValidationError("invalid relation source")
        if self.source.privileged != (
            self.source.source is SourceType.SIMULATOR_ORACLE
        ):
            raise ContractValidationError(
                "relation privileged flag does not match its source"
            )


@dataclass(frozen=True, slots=True)
class AgentNode:
    node_id: str
    state: AgentState
    stamp: FrameStamp
    confidence: float
    source: SourceMetadata
    uncertainty: Uncertainty | None = None

    def __post_init__(self) -> None:
        _require_nonempty(self.node_id, "node_id")
        if self.state.node_id != self.node_id:
            raise ContractValidationError(
                "agent state node_id must match agent node_id"
            )
        _require_probability(self.confidence, "confidence")


@dataclass(frozen=True, slots=True)
class ObjectNode:
    node_id: str
    track_id: str
    detector_id: str | None
    exact_simulator_class: str | None
    semantic_distribution: CategoricalDistribution
    functional_types: tuple[NamedBelief, ...]
    bounding_box: BoundingBox2D | None
    instance_mask: MaskReference | None
    normalized_location: NormalizedPoint | None
    bearing_degrees: float | None
    relative_distance: float | None
    relative_velocity: Vector3 | None
    detector_confidence: float | None
    visibility_probability: float | None
    existence_probability: float | None
    track_age_frames: int
    last_seen: FrameStamp | None
    memory_state: MemoryState
    confidence: float
    source: SourceMetadata
    stamp: FrameStamp
    attributes: tuple[AttributeValue, ...] = ()
    uncertainty: Uncertainty | None = None

    def __post_init__(self) -> None:
        _require_nonempty(self.node_id, "node_id")
        _require_nonempty(self.track_id, "track_id")
        if self.exact_simulator_class is not None and not self.source.privileged:
            raise ContractValidationError(
                "exact_simulator_class may only appear on a privileged oracle node"
            )
        if self.relative_distance is not None:
            _require_nonnegative_finite(self.relative_distance, "relative_distance")
        for name in (
            "detector_confidence",
            "visibility_probability",
            "existence_probability",
            "confidence",
        ):
            value = getattr(self, name)
            if value is not None:
                _require_probability(value, name)
        _require_nonnegative_int(self.track_age_frames, "track_age_frames")
        if self.last_seen is not None:
            if self.last_seen.episode_id != self.stamp.episode_id:
                raise ContractValidationError(
                    "node timestamps must belong to the same episode"
                )
            if self.last_seen.frame_index > self.stamp.frame_index:
                raise ContractValidationError(
                    "last_seen cannot be later than node stamp"
                )
        names = [item.name for item in self.functional_types]
        if len(names) != len(set(names)):
            raise ContractValidationError("functional type names must be unique")


@dataclass(frozen=True, slots=True)
class SSGSnapshot:
    schema_version: str
    graph_id: str
    episode_id: str
    stamp: FrameStamp
    is_macro_step: bool
    agent: AgentNode
    objects: tuple[ObjectNode, ...]
    relations: tuple[Relation, ...]
    confidence: float
    source: SourceMetadata
    uncertainty: Uncertainty | None = None

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractValidationError(
                f"unsupported schema_version {self.schema_version!r}"
            )
        _require_nonempty(self.graph_id, "graph_id")
        _require_nonempty(self.episode_id, "episode_id")
        if self.stamp.episode_id != self.episode_id or self.agent.stamp != self.stamp:
            raise ContractValidationError(
                "graph, agent, and stamp must identify the same frame"
            )
        node_ids = [self.agent.node_id, *(item.node_id for item in self.objects)]
        if len(node_ids) != len(set(node_ids)):
            raise ContractValidationError("graph node IDs must be unique")
        track_ids = [item.track_id for item in self.objects]
        if len(track_ids) != len(set(track_ids)):
            raise ContractValidationError("object track IDs must be unique")
        node_id_set = set(node_ids)
        for relation in self.relations:
            if relation.stamp.episode_id != self.episode_id:
                raise ContractValidationError(
                    "relation episode_id must match graph episode_id"
                )
            if relation.subject_node_id not in node_id_set:
                raise ContractValidationError("relation subject is not a graph node")
            if (
                relation.object_node_id is not None
                and relation.object_node_id not in node_id_set
            ):
                raise ContractValidationError("relation object is not a graph node")
        _require_probability(self.confidence, "confidence")
