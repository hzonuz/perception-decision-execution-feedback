import json
import math
from dataclasses import MISSING, asdict, fields
from functools import cache
from pathlib import Path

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


@cache
def _field_names(record):
    columns = fields(record)
    required = {field.name for field in columns if field.default is MISSING and field.default_factory is MISSING}
    return {field.name for field in columns}, required


def _check_fields(data, record):
    if not isinstance(data, dict):
        raise ValueError("record must be an object")
    names, required = _field_names(record)
    keys = set(data)
    if extra := keys - names:
        raise ValueError(f"unexpected fields: {extra}")
    if missing := required - keys:
        raise ValueError(f"missing fields: {missing}")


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


def _optional_scalar(value, kind):
    return None if value is None else _scalar(value, kind)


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
    _check_fields(data, CaptureFrame)
    return CaptureFrame(
        schema_version=_scalar(data["schema_version"], str),
        episode_id=_scalar(data["episode_id"], str),
        arena_id=_scalar(data["arena_id"], str),
        random_seed=_optional_scalar(data["random_seed"], int),
        stamp=_FrameStamp(data["stamp"]),
        rgb=_ImageReference(data["rgb"]),
        camera=_optional(data["camera"], _CameraCalibration),
        agent=_AgentState(data["agent"]),
        objects=tuple(_ObjectAnnotation(item) for item in _array(data["objects"])),
        lifecycle_events=tuple(_LifecycleEvent(item) for item in _array(data["lifecycle_events"])),
        contact_events=tuple(_ContactEvent(item) for item in _array(data["contact_events"])),
        source=_SourceMetadata(data["source"]),
    )


def _FrameStamp(data):
    _check_fields(data, FrameStamp)
    return FrameStamp(
        episode_id=_scalar(data["episode_id"], str),
        frame_index=_scalar(data["frame_index"], int),
        timestamp_seconds=_scalar(data["timestamp_seconds"], float),
    )


def _ImageReference(data):
    _check_fields(data, ImageReference)
    return ImageReference(
        path=_scalar(data["path"], str),
        width=_scalar(data["width"], int),
        height=_scalar(data["height"], int),
        encoding=ImageEncoding(data["encoding"]),
        sha256=_optional_scalar(data.get("sha256"), str),
    )


def _CameraCalibration(data):
    _check_fields(data, CameraCalibration)
    return CameraCalibration(
        camera_id=_scalar(data["camera_id"], str),
        intrinsics=_optional(data["intrinsics"], _CameraIntrinsics),
        extrinsics=_optional(data["extrinsics"], _CameraExtrinsics),
    )


def _CameraIntrinsics(data):
    _check_fields(data, CameraIntrinsics)
    return CameraIntrinsics(
        width=_scalar(data["width"], int),
        height=_scalar(data["height"], int),
        fx=_scalar(data["fx"], float),
        fy=_scalar(data["fy"], float),
        cx=_scalar(data["cx"], float),
        cy=_scalar(data["cy"], float),
        near_clip=_optional_scalar(data.get("near_clip"), float),
        far_clip=_optional_scalar(data.get("far_clip"), float),
    )


def _CameraExtrinsics(data):
    _check_fields(data, CameraExtrinsics)
    return CameraExtrinsics(
        world_position=_Vector3(data["world_position"]),
        world_rotation=_Quaternion(data["world_rotation"]),
    )


def _Vector3(data):
    _check_fields(data, Vector3)
    return Vector3(
        x=_scalar(data["x"], float),
        y=_scalar(data["y"], float),
        z=_scalar(data["z"], float),
    )


def _Quaternion(data):
    _check_fields(data, Quaternion)
    return Quaternion(
        x=_scalar(data["x"], float),
        y=_scalar(data["y"], float),
        z=_scalar(data["z"], float),
        w=_scalar(data["w"], float),
    )


def _AgentState(data):
    _check_fields(data, AgentState)
    return AgentState(
        node_id=_scalar(data["node_id"], str),
        world_position=_optional(data["world_position"], _Vector3),
        world_rotation=_optional(data["world_rotation"], _Quaternion),
        velocity=_optional(data["velocity"], _Vector3),
        recent_action=_optional(data["recent_action"], _PrimitiveAction),
        health=_optional_scalar(data["health"], float),
        current_option=_optional_scalar(data.get("current_option"), str),
        option_status=_optional_scalar(data.get("option_status"), str),
    )


def _PrimitiveAction(data):
    _check_fields(data, PrimitiveAction)
    return PrimitiveAction(
        forward=_optional_scalar(data["forward"], int),
        rotate=_optional_scalar(data["rotate"], int),
        name=_optional_scalar(data.get("name"), str),
    )


def _ObjectAnnotation(data):
    _check_fields(data, ObjectAnnotation)
    return ObjectAnnotation(
        instance_id=_scalar(data["instance_id"], str),
        exact_simulator_class=_scalar(data["exact_simulator_class"], str),
        semantic_distribution=_CategoricalDistribution(data["semantic_distribution"]),
        functional_types=tuple(_NamedBelief(item) for item in _array(data["functional_types"])),
        world_position=_Vector3(data["world_position"]),
        world_rotation=_Quaternion(data["world_rotation"]),
        dimensions=_Vector3(data["dimensions"]),
        velocity=_optional(data["velocity"], _Vector3),
        bounding_box=_optional(data["bounding_box"], _BoundingBox2D),
        instance_mask=_optional(data["instance_mask"], _MaskReference),
        relative_depth=_optional_scalar(data["relative_depth"], float),
        visibility_fraction=_optional_scalar(data["visibility_fraction"], float),
        occlusion_fraction=_optional_scalar(data["occlusion_fraction"], float),
        attributes=tuple(_AttributeValue(item) for item in _array(data["attributes"])),
        source=_SourceMetadata(data["source"]),
    )


def _CategoricalDistribution(data):
    _check_fields(data, CategoricalDistribution)
    return CategoricalDistribution(
        entries=tuple(_ProbabilityEntry(item) for item in _array(data["entries"])),
        unknown_probability=_scalar(data["unknown_probability"], float),
    )


def _ProbabilityEntry(data):
    _check_fields(data, ProbabilityEntry)
    return ProbabilityEntry(
        label=_scalar(data["label"], str),
        probability=_scalar(data["probability"], float),
    )


def _NamedBelief(data):
    _check_fields(data, NamedBelief)
    return NamedBelief(
        name=_scalar(data["name"], str),
        belief=_BernoulliBelief(data["belief"]),
    )


def _BernoulliBelief(data):
    _check_fields(data, BernoulliBelief)
    return BernoulliBelief(
        probability=_optional_scalar(data["probability"], float),
        source=_SourceMetadata(data["source"]),
        uncertainty=_optional(data.get("uncertainty"), _Uncertainty),
    )


def _SourceMetadata(data):
    _check_fields(data, SourceMetadata)
    return SourceMetadata(
        source=SourceType(data["source"]),
        producer=_scalar(data["producer"], str),
        producer_version=_optional_scalar(data.get("producer_version"), str),
        privileged=_scalar(data.get("privileged", False), bool),
        configuration_id=_optional_scalar(data.get("configuration_id"), str),
    )


def _Uncertainty(data):
    _check_fields(data, Uncertainty)
    return Uncertainty(
        standard_deviation=_optional_scalar(data.get("standard_deviation"), float),
        entropy=_optional_scalar(data.get("entropy"), float),
        lower_bound=_optional_scalar(data.get("lower_bound"), float),
        upper_bound=_optional_scalar(data.get("upper_bound"), float),
        calibration_id=_optional_scalar(data.get("calibration_id"), str),
    )


def _BoundingBox2D(data):
    _check_fields(data, BoundingBox2D)
    return BoundingBox2D(
        x_min=_scalar(data["x_min"], float),
        y_min=_scalar(data["y_min"], float),
        x_max=_scalar(data["x_max"], float),
        y_max=_scalar(data["y_max"], float),
        image_width=_scalar(data["image_width"], int),
        image_height=_scalar(data["image_height"], int),
    )


def _MaskReference(data):
    _check_fields(data, MaskReference)
    return MaskReference(
        path=_scalar(data["path"], str),
        encoding=MaskEncoding(data["encoding"]),
        width=_scalar(data["width"], int),
        height=_scalar(data["height"], int),
        instance_value=_optional_scalar(data.get("instance_value"), int),
    )


def _AttributeValue(data):
    _check_fields(data, AttributeValue)
    return AttributeValue(
        name=_scalar(data["name"], str),
        value=_scalar_value(data["value"]),
        confidence=_optional_scalar(data["confidence"], float),
        source=_SourceMetadata(data["source"]),
    )


def _LifecycleEvent(data):
    _check_fields(data, LifecycleEvent)
    return LifecycleEvent(
        instance_id=_scalar(data["instance_id"], str),
        event=LifecycleEventType(data["event"]),
        stamp=_FrameStamp(data["stamp"]),
        reason=_optional_scalar(data["reason"], str),
        source=_SourceMetadata(data["source"]),
    )


def _ContactEvent(data):
    _check_fields(data, ContactEvent)
    return ContactEvent(
        subject_instance_id=_scalar(data["subject_instance_id"], str),
        object_instance_id=_scalar(data["object_instance_id"], str),
        stamp=_FrameStamp(data["stamp"]),
        impulse=_optional_scalar(data["impulse"], float),
        contact_point=_optional(data["contact_point"], _Vector3),
        source=_SourceMetadata(data["source"]),
    )


def _SSGSnapshot(data):
    _check_fields(data, SSGSnapshot)
    return SSGSnapshot(
        schema_version=_scalar(data["schema_version"], str),
        graph_id=_scalar(data["graph_id"], str),
        episode_id=_scalar(data["episode_id"], str),
        stamp=_FrameStamp(data["stamp"]),
        is_macro_step=_scalar(data["is_macro_step"], bool),
        agent=_AgentNode(data["agent"]),
        objects=tuple(_ObjectNode(item) for item in _array(data["objects"])),
        relations=tuple(_Relation(item) for item in _array(data["relations"])),
        confidence=_scalar(data["confidence"], float),
        source=_SourceMetadata(data["source"]),
        uncertainty=_optional(data.get("uncertainty"), _Uncertainty),
    )


def _AgentNode(data):
    _check_fields(data, AgentNode)
    return AgentNode(
        node_id=_scalar(data["node_id"], str),
        state=_AgentState(data["state"]),
        stamp=_FrameStamp(data["stamp"]),
        confidence=_scalar(data["confidence"], float),
        source=_SourceMetadata(data["source"]),
        uncertainty=_optional(data.get("uncertainty"), _Uncertainty),
    )


def _ObjectNode(data):
    _check_fields(data, ObjectNode)
    return ObjectNode(
        node_id=_scalar(data["node_id"], str),
        track_id=_scalar(data["track_id"], str),
        detector_id=_optional_scalar(data["detector_id"], str),
        exact_simulator_class=_optional_scalar(data["exact_simulator_class"], str),
        semantic_distribution=_CategoricalDistribution(data["semantic_distribution"]),
        functional_types=tuple(_NamedBelief(item) for item in _array(data["functional_types"])),
        bounding_box=_optional(data["bounding_box"], _BoundingBox2D),
        instance_mask=_optional(data["instance_mask"], _MaskReference),
        normalized_location=_optional(data["normalized_location"], _NormalizedPoint),
        bearing_degrees=_optional_scalar(data["bearing_degrees"], float),
        relative_distance=_optional_scalar(data["relative_distance"], float),
        relative_velocity=_optional(data["relative_velocity"], _Vector3),
        detector_confidence=_optional_scalar(data["detector_confidence"], float),
        visibility_probability=_optional_scalar(data["visibility_probability"], float),
        existence_probability=_optional_scalar(data["existence_probability"], float),
        track_age_frames=_scalar(data["track_age_frames"], int),
        last_seen=_optional(data["last_seen"], _FrameStamp),
        memory_state=MemoryState(data["memory_state"]),
        confidence=_scalar(data["confidence"], float),
        source=_SourceMetadata(data["source"]),
        stamp=_FrameStamp(data["stamp"]),
        attributes=tuple(_AttributeValue(item) for item in _array(data.get("attributes", ()))),
        uncertainty=_optional(data.get("uncertainty"), _Uncertainty),
    )


def _NormalizedPoint(data):
    _check_fields(data, NormalizedPoint)
    return NormalizedPoint(
        x=_scalar(data["x"], float),
        y=_scalar(data["y"], float),
    )


def _Relation(data):
    _check_fields(data, Relation)
    return Relation(
        subject_node_id=_scalar(data["subject_node_id"], str),
        predicate=RelationPredicate(data["predicate"]),
        object_node_id=_optional_scalar(data["object_node_id"], str),
        symbolic_value=_scalar_value(data["symbolic_value"]),
        probability=_scalar(data["probability"], float),
        source=_SourceMetadata(data["source"]),
        stamp=_FrameStamp(data["stamp"]),
        age_frames=_scalar(data["age_frames"], int),
        evidence=tuple(_scalar(item, str) for item in _array(data.get("evidence", ()))),
        uncertainty=_optional(data.get("uncertainty"), _Uncertainty),
    )


capture_from_dict = _CaptureFrame
oracle_from_dict = _SSGSnapshot
