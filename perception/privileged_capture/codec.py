"""Explicit readers for version-1 capture and oracle JSON; no runtime type reflection."""

from dataclasses import asdict
import json
from pathlib import Path
import math
from perception.privileged_capture.models import (
    SourceType,
    MemoryState,
    FrameStamp,
    SourceMetadata,
    Uncertainty,
    ProbabilityEntry,
    CategoricalDistribution,
    BernoulliBelief,
    NamedBelief,
    AttributeValue,
    Vector3,
    Quaternion,
    NormalizedPoint,
    BoundingBox2D,
    ImageEncoding,
    ImageReference,
    MaskEncoding,
    MaskReference,
    CameraIntrinsics,
    CameraExtrinsics,
    CameraCalibration,
    PrimitiveAction,
    AgentState,
    LifecycleEventType,
    LifecycleEvent,
    ContactEvent,
    ObjectAnnotation,
    CaptureFrame,
    RelationPredicate,
    Relation,
    AgentNode,
    ObjectNode,
    SSGSnapshot,
)


def _object(data, names, required):
    if not isinstance(data, dict):
        raise ValueError("record must be an object")
    if set(data) - set(names):
        raise ValueError(f"unexpected fields: {set(data) - set(names)}")
    if set(required) - set(data):
        raise ValueError(f"missing fields: {set(required) - set(data)}")
    return data


def _scalar(value, kind):
    if kind is float:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("expected a finite number")
        return float(value)
    if type(value) is not kind:
        raise ValueError(f"expected {kind.__name__}")
    return value


def _array(value):
    if not isinstance(value, (list, tuple)):
        raise ValueError("expected an array")
    return value


def _optional(value, reader):
    return None if value is None else reader(value)


def _scalar_value(value):
    if value is None or type(value) in (str, int, bool):
        return value
    return _scalar(value, float)


def capture_dict(record):
    return json.loads(json.dumps(asdict(record), allow_nan=False))


def read_capture(path):
    return capture_from_dict(json.loads(Path(path).read_text()))


def read_oracle(path):
    return oracle_from_dict(json.loads(Path(path).read_text()))


def _CaptureFrame(data):
    data = _object(
        data,
        [
            "schema_version",
            "episode_id",
            "arena_id",
            "random_seed",
            "stamp",
            "rgb",
            "camera",
            "agent",
            "objects",
            "lifecycle_events",
            "contact_events",
            "source",
        ],
        [
            "schema_version",
            "episode_id",
            "arena_id",
            "random_seed",
            "stamp",
            "rgb",
            "camera",
            "agent",
            "objects",
            "lifecycle_events",
            "contact_events",
            "source",
        ],
    )
    values = {}
    if "schema_version" in data:
        values["schema_version"] = _scalar(data["schema_version"], str)
    if "episode_id" in data:
        values["episode_id"] = _scalar(data["episode_id"], str)
    if "arena_id" in data:
        values["arena_id"] = _scalar(data["arena_id"], str)
    if "random_seed" in data:
        values["random_seed"] = _optional(
            data["random_seed"], lambda value: _scalar(value, int)
        )
    if "stamp" in data:
        values["stamp"] = _FrameStamp(data["stamp"])
    if "rgb" in data:
        values["rgb"] = _ImageReference(data["rgb"])
    if "camera" in data:
        values["camera"] = _optional(
            data["camera"], lambda value: _CameraCalibration(value)
        )
    if "agent" in data:
        values["agent"] = _AgentState(data["agent"])
    if "objects" in data:
        values["objects"] = tuple(
            _ObjectAnnotation(item) for item in _array(data["objects"])
        )
    if "lifecycle_events" in data:
        values["lifecycle_events"] = tuple(
            _LifecycleEvent(item) for item in _array(data["lifecycle_events"])
        )
    if "contact_events" in data:
        values["contact_events"] = tuple(
            _ContactEvent(item) for item in _array(data["contact_events"])
        )
    if "source" in data:
        values["source"] = _SourceMetadata(data["source"])
    return CaptureFrame(**values)


def _FrameStamp(data):
    data = _object(
        data,
        ["episode_id", "frame_index", "timestamp_seconds"],
        ["episode_id", "frame_index", "timestamp_seconds"],
    )
    values = {}
    if "episode_id" in data:
        values["episode_id"] = _scalar(data["episode_id"], str)
    if "frame_index" in data:
        values["frame_index"] = _scalar(data["frame_index"], int)
    if "timestamp_seconds" in data:
        values["timestamp_seconds"] = _scalar(data["timestamp_seconds"], float)
    return FrameStamp(**values)


def _ImageReference(data):
    data = _object(
        data,
        ["path", "width", "height", "encoding", "sha256"],
        ["path", "width", "height", "encoding"],
    )
    values = {}
    if "path" in data:
        values["path"] = _scalar(data["path"], str)
    if "width" in data:
        values["width"] = _scalar(data["width"], int)
    if "height" in data:
        values["height"] = _scalar(data["height"], int)
    if "encoding" in data:
        values["encoding"] = ImageEncoding(data["encoding"])
    if "sha256" in data:
        values["sha256"] = _optional(data["sha256"], lambda value: _scalar(value, str))
    return ImageReference(**values)


def _CameraCalibration(data):
    data = _object(
        data,
        ["camera_id", "intrinsics", "extrinsics"],
        ["camera_id", "intrinsics", "extrinsics"],
    )
    values = {}
    if "camera_id" in data:
        values["camera_id"] = _scalar(data["camera_id"], str)
    if "intrinsics" in data:
        values["intrinsics"] = _optional(
            data["intrinsics"], lambda value: _CameraIntrinsics(value)
        )
    if "extrinsics" in data:
        values["extrinsics"] = _optional(
            data["extrinsics"], lambda value: _CameraExtrinsics(value)
        )
    return CameraCalibration(**values)


def _CameraIntrinsics(data):
    data = _object(
        data,
        ["width", "height", "fx", "fy", "cx", "cy", "near_clip", "far_clip"],
        ["width", "height", "fx", "fy", "cx", "cy"],
    )
    values = {}
    if "width" in data:
        values["width"] = _scalar(data["width"], int)
    if "height" in data:
        values["height"] = _scalar(data["height"], int)
    if "fx" in data:
        values["fx"] = _scalar(data["fx"], float)
    if "fy" in data:
        values["fy"] = _scalar(data["fy"], float)
    if "cx" in data:
        values["cx"] = _scalar(data["cx"], float)
    if "cy" in data:
        values["cy"] = _scalar(data["cy"], float)
    if "near_clip" in data:
        values["near_clip"] = _optional(
            data["near_clip"], lambda value: _scalar(value, float)
        )
    if "far_clip" in data:
        values["far_clip"] = _optional(
            data["far_clip"], lambda value: _scalar(value, float)
        )
    return CameraIntrinsics(**values)


def _CameraExtrinsics(data):
    data = _object(
        data, ["world_position", "world_rotation"], ["world_position", "world_rotation"]
    )
    values = {}
    if "world_position" in data:
        values["world_position"] = _Vector3(data["world_position"])
    if "world_rotation" in data:
        values["world_rotation"] = _Quaternion(data["world_rotation"])
    return CameraExtrinsics(**values)


def _Vector3(data):
    data = _object(data, ["x", "y", "z"], ["x", "y", "z"])
    values = {}
    if "x" in data:
        values["x"] = _scalar(data["x"], float)
    if "y" in data:
        values["y"] = _scalar(data["y"], float)
    if "z" in data:
        values["z"] = _scalar(data["z"], float)
    return Vector3(**values)


def _Quaternion(data):
    data = _object(data, ["x", "y", "z", "w"], ["x", "y", "z", "w"])
    values = {}
    if "x" in data:
        values["x"] = _scalar(data["x"], float)
    if "y" in data:
        values["y"] = _scalar(data["y"], float)
    if "z" in data:
        values["z"] = _scalar(data["z"], float)
    if "w" in data:
        values["w"] = _scalar(data["w"], float)
    return Quaternion(**values)


def _AgentState(data):
    data = _object(
        data,
        [
            "node_id",
            "world_position",
            "world_rotation",
            "velocity",
            "recent_action",
            "health",
            "current_option",
            "option_status",
        ],
        [
            "node_id",
            "world_position",
            "world_rotation",
            "velocity",
            "recent_action",
            "health",
        ],
    )
    values = {}
    if "node_id" in data:
        values["node_id"] = _scalar(data["node_id"], str)
    if "world_position" in data:
        values["world_position"] = _optional(
            data["world_position"], lambda value: _Vector3(value)
        )
    if "world_rotation" in data:
        values["world_rotation"] = _optional(
            data["world_rotation"], lambda value: _Quaternion(value)
        )
    if "velocity" in data:
        values["velocity"] = _optional(data["velocity"], lambda value: _Vector3(value))
    if "recent_action" in data:
        values["recent_action"] = _optional(
            data["recent_action"], lambda value: _PrimitiveAction(value)
        )
    if "health" in data:
        values["health"] = _optional(
            data["health"], lambda value: _scalar(value, float)
        )
    if "current_option" in data:
        values["current_option"] = _optional(
            data["current_option"], lambda value: _scalar(value, str)
        )
    if "option_status" in data:
        values["option_status"] = _optional(
            data["option_status"], lambda value: _scalar(value, str)
        )
    return AgentState(**values)


def _PrimitiveAction(data):
    data = _object(data, ["forward", "rotate", "name"], ["forward", "rotate"])
    values = {}
    if "forward" in data:
        values["forward"] = _optional(
            data["forward"], lambda value: _scalar(value, int)
        )
    if "rotate" in data:
        values["rotate"] = _optional(data["rotate"], lambda value: _scalar(value, int))
    if "name" in data:
        values["name"] = _optional(data["name"], lambda value: _scalar(value, str))
    return PrimitiveAction(**values)


def _ObjectAnnotation(data):
    data = _object(
        data,
        [
            "instance_id",
            "exact_simulator_class",
            "semantic_distribution",
            "functional_types",
            "world_position",
            "world_rotation",
            "dimensions",
            "velocity",
            "bounding_box",
            "instance_mask",
            "relative_depth",
            "visibility_fraction",
            "occlusion_fraction",
            "attributes",
            "source",
        ],
        [
            "instance_id",
            "exact_simulator_class",
            "semantic_distribution",
            "functional_types",
            "world_position",
            "world_rotation",
            "dimensions",
            "velocity",
            "bounding_box",
            "instance_mask",
            "relative_depth",
            "visibility_fraction",
            "occlusion_fraction",
            "attributes",
            "source",
        ],
    )
    values = {}
    if "instance_id" in data:
        values["instance_id"] = _scalar(data["instance_id"], str)
    if "exact_simulator_class" in data:
        values["exact_simulator_class"] = _scalar(data["exact_simulator_class"], str)
    if "semantic_distribution" in data:
        values["semantic_distribution"] = _CategoricalDistribution(
            data["semantic_distribution"]
        )
    if "functional_types" in data:
        values["functional_types"] = tuple(
            _NamedBelief(item) for item in _array(data["functional_types"])
        )
    if "world_position" in data:
        values["world_position"] = _Vector3(data["world_position"])
    if "world_rotation" in data:
        values["world_rotation"] = _Quaternion(data["world_rotation"])
    if "dimensions" in data:
        values["dimensions"] = _Vector3(data["dimensions"])
    if "velocity" in data:
        values["velocity"] = _optional(data["velocity"], lambda value: _Vector3(value))
    if "bounding_box" in data:
        values["bounding_box"] = _optional(
            data["bounding_box"], lambda value: _BoundingBox2D(value)
        )
    if "instance_mask" in data:
        values["instance_mask"] = _optional(
            data["instance_mask"], lambda value: _MaskReference(value)
        )
    if "relative_depth" in data:
        values["relative_depth"] = _optional(
            data["relative_depth"], lambda value: _scalar(value, float)
        )
    if "visibility_fraction" in data:
        values["visibility_fraction"] = _optional(
            data["visibility_fraction"], lambda value: _scalar(value, float)
        )
    if "occlusion_fraction" in data:
        values["occlusion_fraction"] = _optional(
            data["occlusion_fraction"], lambda value: _scalar(value, float)
        )
    if "attributes" in data:
        values["attributes"] = tuple(
            _AttributeValue(item) for item in _array(data["attributes"])
        )
    if "source" in data:
        values["source"] = _SourceMetadata(data["source"])
    return ObjectAnnotation(**values)


def _CategoricalDistribution(data):
    data = _object(
        data, ["entries", "unknown_probability"], ["entries", "unknown_probability"]
    )
    values = {}
    if "entries" in data:
        values["entries"] = tuple(
            _ProbabilityEntry(item) for item in _array(data["entries"])
        )
    if "unknown_probability" in data:
        values["unknown_probability"] = _scalar(data["unknown_probability"], float)
    return CategoricalDistribution(**values)


def _ProbabilityEntry(data):
    data = _object(data, ["label", "probability"], ["label", "probability"])
    values = {}
    if "label" in data:
        values["label"] = _scalar(data["label"], str)
    if "probability" in data:
        values["probability"] = _scalar(data["probability"], float)
    return ProbabilityEntry(**values)


def _NamedBelief(data):
    data = _object(data, ["name", "belief"], ["name", "belief"])
    values = {}
    if "name" in data:
        values["name"] = _scalar(data["name"], str)
    if "belief" in data:
        values["belief"] = _BernoulliBelief(data["belief"])
    return NamedBelief(**values)


def _BernoulliBelief(data):
    data = _object(
        data, ["probability", "source", "uncertainty"], ["probability", "source"]
    )
    values = {}
    if "probability" in data:
        values["probability"] = _optional(
            data["probability"], lambda value: _scalar(value, float)
        )
    if "source" in data:
        values["source"] = _SourceMetadata(data["source"])
    if "uncertainty" in data:
        values["uncertainty"] = _optional(
            data["uncertainty"], lambda value: _Uncertainty(value)
        )
    return BernoulliBelief(**values)


def _SourceMetadata(data):
    data = _object(
        data,
        ["source", "producer", "producer_version", "privileged", "configuration_id"],
        ["source", "producer"],
    )
    values = {}
    if "source" in data:
        values["source"] = SourceType(data["source"])
    if "producer" in data:
        values["producer"] = _scalar(data["producer"], str)
    if "producer_version" in data:
        values["producer_version"] = _optional(
            data["producer_version"], lambda value: _scalar(value, str)
        )
    if "privileged" in data:
        values["privileged"] = _scalar(data["privileged"], bool)
    if "configuration_id" in data:
        values["configuration_id"] = _optional(
            data["configuration_id"], lambda value: _scalar(value, str)
        )
    return SourceMetadata(**values)


def _Uncertainty(data):
    data = _object(
        data,
        [
            "standard_deviation",
            "entropy",
            "lower_bound",
            "upper_bound",
            "calibration_id",
        ],
        [],
    )
    values = {}
    if "standard_deviation" in data:
        values["standard_deviation"] = _optional(
            data["standard_deviation"], lambda value: _scalar(value, float)
        )
    if "entropy" in data:
        values["entropy"] = _optional(
            data["entropy"], lambda value: _scalar(value, float)
        )
    if "lower_bound" in data:
        values["lower_bound"] = _optional(
            data["lower_bound"], lambda value: _scalar(value, float)
        )
    if "upper_bound" in data:
        values["upper_bound"] = _optional(
            data["upper_bound"], lambda value: _scalar(value, float)
        )
    if "calibration_id" in data:
        values["calibration_id"] = _optional(
            data["calibration_id"], lambda value: _scalar(value, str)
        )
    return Uncertainty(**values)


def _BoundingBox2D(data):
    data = _object(
        data,
        ["x_min", "y_min", "x_max", "y_max", "image_width", "image_height"],
        ["x_min", "y_min", "x_max", "y_max", "image_width", "image_height"],
    )
    values = {}
    if "x_min" in data:
        values["x_min"] = _scalar(data["x_min"], float)
    if "y_min" in data:
        values["y_min"] = _scalar(data["y_min"], float)
    if "x_max" in data:
        values["x_max"] = _scalar(data["x_max"], float)
    if "y_max" in data:
        values["y_max"] = _scalar(data["y_max"], float)
    if "image_width" in data:
        values["image_width"] = _scalar(data["image_width"], int)
    if "image_height" in data:
        values["image_height"] = _scalar(data["image_height"], int)
    return BoundingBox2D(**values)


def _MaskReference(data):
    data = _object(
        data,
        ["path", "encoding", "width", "height", "instance_value"],
        ["path", "encoding", "width", "height"],
    )
    values = {}
    if "path" in data:
        values["path"] = _scalar(data["path"], str)
    if "encoding" in data:
        values["encoding"] = MaskEncoding(data["encoding"])
    if "width" in data:
        values["width"] = _scalar(data["width"], int)
    if "height" in data:
        values["height"] = _scalar(data["height"], int)
    if "instance_value" in data:
        values["instance_value"] = _optional(
            data["instance_value"], lambda value: _scalar(value, int)
        )
    return MaskReference(**values)


def _AttributeValue(data):
    data = _object(
        data,
        ["name", "value", "confidence", "source"],
        ["name", "value", "confidence", "source"],
    )
    values = {}
    if "name" in data:
        values["name"] = _scalar(data["name"], str)
    if "value" in data:
        values["value"] = _scalar_value(data["value"])
    if "confidence" in data:
        values["confidence"] = _optional(
            data["confidence"], lambda value: _scalar(value, float)
        )
    if "source" in data:
        values["source"] = _SourceMetadata(data["source"])
    return AttributeValue(**values)


def _LifecycleEvent(data):
    data = _object(
        data,
        ["instance_id", "event", "stamp", "reason", "source"],
        ["instance_id", "event", "stamp", "reason", "source"],
    )
    values = {}
    if "instance_id" in data:
        values["instance_id"] = _scalar(data["instance_id"], str)
    if "event" in data:
        values["event"] = LifecycleEventType(data["event"])
    if "stamp" in data:
        values["stamp"] = _FrameStamp(data["stamp"])
    if "reason" in data:
        values["reason"] = _optional(data["reason"], lambda value: _scalar(value, str))
    if "source" in data:
        values["source"] = _SourceMetadata(data["source"])
    return LifecycleEvent(**values)


def _ContactEvent(data):
    data = _object(
        data,
        [
            "subject_instance_id",
            "object_instance_id",
            "stamp",
            "impulse",
            "contact_point",
            "source",
        ],
        [
            "subject_instance_id",
            "object_instance_id",
            "stamp",
            "impulse",
            "contact_point",
            "source",
        ],
    )
    values = {}
    if "subject_instance_id" in data:
        values["subject_instance_id"] = _scalar(data["subject_instance_id"], str)
    if "object_instance_id" in data:
        values["object_instance_id"] = _scalar(data["object_instance_id"], str)
    if "stamp" in data:
        values["stamp"] = _FrameStamp(data["stamp"])
    if "impulse" in data:
        values["impulse"] = _optional(
            data["impulse"], lambda value: _scalar(value, float)
        )
    if "contact_point" in data:
        values["contact_point"] = _optional(
            data["contact_point"], lambda value: _Vector3(value)
        )
    if "source" in data:
        values["source"] = _SourceMetadata(data["source"])
    return ContactEvent(**values)


def _SSGSnapshot(data):
    data = _object(
        data,
        [
            "schema_version",
            "graph_id",
            "episode_id",
            "stamp",
            "is_macro_step",
            "agent",
            "objects",
            "relations",
            "confidence",
            "source",
            "uncertainty",
        ],
        [
            "schema_version",
            "graph_id",
            "episode_id",
            "stamp",
            "is_macro_step",
            "agent",
            "objects",
            "relations",
            "confidence",
            "source",
        ],
    )
    values = {}
    if "schema_version" in data:
        values["schema_version"] = _scalar(data["schema_version"], str)
    if "graph_id" in data:
        values["graph_id"] = _scalar(data["graph_id"], str)
    if "episode_id" in data:
        values["episode_id"] = _scalar(data["episode_id"], str)
    if "stamp" in data:
        values["stamp"] = _FrameStamp(data["stamp"])
    if "is_macro_step" in data:
        values["is_macro_step"] = _scalar(data["is_macro_step"], bool)
    if "agent" in data:
        values["agent"] = _AgentNode(data["agent"])
    if "objects" in data:
        values["objects"] = tuple(_ObjectNode(item) for item in _array(data["objects"]))
    if "relations" in data:
        values["relations"] = tuple(
            _Relation(item) for item in _array(data["relations"])
        )
    if "confidence" in data:
        values["confidence"] = _scalar(data["confidence"], float)
    if "source" in data:
        values["source"] = _SourceMetadata(data["source"])
    if "uncertainty" in data:
        values["uncertainty"] = _optional(
            data["uncertainty"], lambda value: _Uncertainty(value)
        )
    return SSGSnapshot(**values)


def _AgentNode(data):
    data = _object(
        data,
        ["node_id", "state", "stamp", "confidence", "source", "uncertainty"],
        ["node_id", "state", "stamp", "confidence", "source"],
    )
    values = {}
    if "node_id" in data:
        values["node_id"] = _scalar(data["node_id"], str)
    if "state" in data:
        values["state"] = _AgentState(data["state"])
    if "stamp" in data:
        values["stamp"] = _FrameStamp(data["stamp"])
    if "confidence" in data:
        values["confidence"] = _scalar(data["confidence"], float)
    if "source" in data:
        values["source"] = _SourceMetadata(data["source"])
    if "uncertainty" in data:
        values["uncertainty"] = _optional(
            data["uncertainty"], lambda value: _Uncertainty(value)
        )
    return AgentNode(**values)


def _ObjectNode(data):
    data = _object(
        data,
        [
            "node_id",
            "track_id",
            "detector_id",
            "exact_simulator_class",
            "semantic_distribution",
            "functional_types",
            "bounding_box",
            "instance_mask",
            "normalized_location",
            "bearing_degrees",
            "relative_distance",
            "relative_velocity",
            "detector_confidence",
            "visibility_probability",
            "existence_probability",
            "track_age_frames",
            "last_seen",
            "memory_state",
            "confidence",
            "source",
            "stamp",
            "attributes",
            "uncertainty",
        ],
        [
            "node_id",
            "track_id",
            "detector_id",
            "exact_simulator_class",
            "semantic_distribution",
            "functional_types",
            "bounding_box",
            "instance_mask",
            "normalized_location",
            "bearing_degrees",
            "relative_distance",
            "relative_velocity",
            "detector_confidence",
            "visibility_probability",
            "existence_probability",
            "track_age_frames",
            "last_seen",
            "memory_state",
            "confidence",
            "source",
            "stamp",
        ],
    )
    values = {}
    if "node_id" in data:
        values["node_id"] = _scalar(data["node_id"], str)
    if "track_id" in data:
        values["track_id"] = _scalar(data["track_id"], str)
    if "detector_id" in data:
        values["detector_id"] = _optional(
            data["detector_id"], lambda value: _scalar(value, str)
        )
    if "exact_simulator_class" in data:
        values["exact_simulator_class"] = _optional(
            data["exact_simulator_class"], lambda value: _scalar(value, str)
        )
    if "semantic_distribution" in data:
        values["semantic_distribution"] = _CategoricalDistribution(
            data["semantic_distribution"]
        )
    if "functional_types" in data:
        values["functional_types"] = tuple(
            _NamedBelief(item) for item in _array(data["functional_types"])
        )
    if "bounding_box" in data:
        values["bounding_box"] = _optional(
            data["bounding_box"], lambda value: _BoundingBox2D(value)
        )
    if "instance_mask" in data:
        values["instance_mask"] = _optional(
            data["instance_mask"], lambda value: _MaskReference(value)
        )
    if "normalized_location" in data:
        values["normalized_location"] = _optional(
            data["normalized_location"], lambda value: _NormalizedPoint(value)
        )
    if "bearing_degrees" in data:
        values["bearing_degrees"] = _optional(
            data["bearing_degrees"], lambda value: _scalar(value, float)
        )
    if "relative_distance" in data:
        values["relative_distance"] = _optional(
            data["relative_distance"], lambda value: _scalar(value, float)
        )
    if "relative_velocity" in data:
        values["relative_velocity"] = _optional(
            data["relative_velocity"], lambda value: _Vector3(value)
        )
    if "detector_confidence" in data:
        values["detector_confidence"] = _optional(
            data["detector_confidence"], lambda value: _scalar(value, float)
        )
    if "visibility_probability" in data:
        values["visibility_probability"] = _optional(
            data["visibility_probability"], lambda value: _scalar(value, float)
        )
    if "existence_probability" in data:
        values["existence_probability"] = _optional(
            data["existence_probability"], lambda value: _scalar(value, float)
        )
    if "track_age_frames" in data:
        values["track_age_frames"] = _scalar(data["track_age_frames"], int)
    if "last_seen" in data:
        values["last_seen"] = _optional(
            data["last_seen"], lambda value: _FrameStamp(value)
        )
    if "memory_state" in data:
        values["memory_state"] = MemoryState(data["memory_state"])
    if "confidence" in data:
        values["confidence"] = _scalar(data["confidence"], float)
    if "source" in data:
        values["source"] = _SourceMetadata(data["source"])
    if "stamp" in data:
        values["stamp"] = _FrameStamp(data["stamp"])
    if "attributes" in data:
        values["attributes"] = tuple(
            _AttributeValue(item) for item in _array(data["attributes"])
        )
    if "uncertainty" in data:
        values["uncertainty"] = _optional(
            data["uncertainty"], lambda value: _Uncertainty(value)
        )
    return ObjectNode(**values)


def _NormalizedPoint(data):
    data = _object(data, ["x", "y"], ["x", "y"])
    values = {}
    if "x" in data:
        values["x"] = _scalar(data["x"], float)
    if "y" in data:
        values["y"] = _scalar(data["y"], float)
    return NormalizedPoint(**values)


def _Relation(data):
    data = _object(
        data,
        [
            "subject_node_id",
            "predicate",
            "object_node_id",
            "symbolic_value",
            "probability",
            "source",
            "stamp",
            "age_frames",
            "evidence",
            "uncertainty",
        ],
        [
            "subject_node_id",
            "predicate",
            "object_node_id",
            "symbolic_value",
            "probability",
            "source",
            "stamp",
            "age_frames",
        ],
    )
    values = {}
    if "subject_node_id" in data:
        values["subject_node_id"] = _scalar(data["subject_node_id"], str)
    if "predicate" in data:
        values["predicate"] = RelationPredicate(data["predicate"])
    if "object_node_id" in data:
        values["object_node_id"] = _optional(
            data["object_node_id"], lambda value: _scalar(value, str)
        )
    if "symbolic_value" in data:
        values["symbolic_value"] = _scalar_value(data["symbolic_value"])
    if "probability" in data:
        values["probability"] = _scalar(data["probability"], float)
    if "source" in data:
        values["source"] = _SourceMetadata(data["source"])
    if "stamp" in data:
        values["stamp"] = _FrameStamp(data["stamp"])
    if "age_frames" in data:
        values["age_frames"] = _scalar(data["age_frames"], int)
    if "evidence" in data:
        values["evidence"] = tuple(
            _scalar(item, str) for item in _array(data["evidence"])
        )
    if "uncertainty" in data:
        values["uncertainty"] = _optional(
            data["uncertainty"], lambda value: _Uncertainty(value)
        )
    return Relation(**values)


capture_from_dict = _CaptureFrame
oracle_from_dict = _SSGSnapshot
