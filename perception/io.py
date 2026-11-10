"""Explicit version-2 runtime files. Arrays are PNGs beside their JSON record.

Capture/oracle version-1 codecs belong to privileged_capture, never this module.
"""

from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from perception.types import Agent, Detection, Frame, Graph, Node, Relation, Track

VERSION = "2.0.0"


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"output already exists: {path}")
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with path.open("x") as handle:
        handle.write(payload)


def _read(path, kind):
    data = json.loads(Path(path).read_text())
    if data.get("version") != VERSION or data.get("kind") != kind:
        raise ValueError(f"expected version {VERSION} {kind}")
    if (
        not isinstance(data.get("episode"), str)
        or not data["episode"]
        or type(data.get("index")) is not int
        or data["index"] < 0
    ):
        raise ValueError("invalid runtime episode or frame index")
    if (
        type(data.get("time")) not in (int, float)
        or not math.isfinite(data["time"])
        or data["time"] < 0
    ):
        raise ValueError("invalid runtime timestamp")
    if kind != "graph" and any(
        type(data.get(k)) is not int or data[k] <= 0 for k in ("width", "height")
    ):
        raise ValueError("runtime image dimensions must be positive integers")
    return data


def _metadata(frame):
    return {
        "episode": frame.episode,
        "index": frame.index,
        "time": frame.time,
        "height": frame.image.shape[0],
        "width": frame.image.shape[1],
    }


def _mask(path, value, index):
    if value is None:
        return None
    name = f"{Path(path).stem}_mask_{index:04d}.png"
    target = Path(path).parent / name
    if target.exists():
        raise FileExistsError(target)
    with target.open("xb") as handle:
        Image.fromarray(value).save(handle, format="PNG")
    return name


def _load_mask(path, name):
    if name is None:
        return None
    root = Path(path).parent.resolve()
    target = (root / name).resolve()
    if not target.is_relative_to(root):
        raise ValueError("mask path must remain inside the output directory")
    with Image.open(target) as image:
        mask = np.asarray(image.convert("1"), dtype=bool)
    mask.flags.writeable = False
    return mask


def save_detections(path, frame: Frame, detections: list[Detection]):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    objects = []
    for i, d in enumerate(detections):
        objects.append(
            {
                "id": d.id,
                "box": d.box,
                "scores": d.scores,
                "unknown": d.unknown,
                "confidence": d.confidence,
                "mask": _mask(path, d.mask, i),
            }
        )
    _write(
        path,
        {
            "version": VERSION,
            "kind": "detections",
            **_metadata(frame),
            "objects": objects,
        },
    )


def load_detections(path):
    data = _read(path, "detections")
    objects = [
        Detection(
            d["id"],
            tuple(d["box"]),
            d["scores"],
            d["unknown"],
            d["confidence"],
            _load_mask(path, d["mask"]),
        )
        for d in data["objects"]
    ]
    if len({d.id for d in objects}) != len(objects):
        raise ValueError("duplicate detection IDs")
    for item in objects:
        if (
            item.box[2] > data["width"]
            or item.box[3] > data["height"]
            or (
                item.mask is not None
                and item.mask.shape != (data["height"], data["width"])
            )
        ):
            raise ValueError(
                "detection geometry does not match the saved image dimensions"
            )
    return {k: data[k] for k in ("episode", "index", "time")}, objects


def save_tracks(path, frame: Frame, tracks: list[Track]):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    objects = []
    for i, track in enumerate(tracks):
        # Masks can be large: avoid dataclasses.asdict's deep copy of the array.
        d = {
            name: getattr(track, name)
            for name in (
                "id",
                "box",
                "scores",
                "unknown",
                "visibility",
                "existence",
                "age",
                "hits",
                "misses",
                "last_seen",
                "last_seen_time",
                "lifecycle",
                "detector_id",
                "confidence",
                "visibility_probability",
                "association_confidence",
                "velocity",
                "relative_depth",
                "occluder_id",
                "termination_reason",
            )
        }
        d["mask"] = _mask(path, track.mask, i)
        objects.append(d)
    _write(
        path,
        {"version": VERSION, "kind": "tracks", **_metadata(frame), "objects": objects},
    )


def load_tracks(path):
    data = _read(path, "tracks")
    tracks = []
    for d in data["objects"]:
        d = dict(
            d,
            box=tuple(d["box"]),
            mask=_load_mask(path, d["mask"]),
            velocity=None if d["velocity"] is None else tuple(d["velocity"]),
        )
        tracks.append(Track(**d))
    ids = {t.id for t in tracks}
    if len(ids) != len(tracks) or any(
        t.occluder_id is not None and t.occluder_id not in ids for t in tracks
    ):
        raise ValueError("invalid track references")
    if any(
        t.last_seen > data["index"] or t.last_seen_time > data["time"] for t in tracks
    ):
        raise ValueError("track observation cannot be in the future")
    return {k: data[k] for k in ("episode", "index", "time")}, tracks


def graph_dict(graph: Graph):
    return {"version": VERSION, "kind": "graph", **asdict(graph)}


def graph_from_dict(data):
    data = dict(data)
    if data.pop("version", None) != VERSION or data.pop("kind", None) != "graph":
        raise ValueError("expected version-2 runtime graph")
    nodes = []
    for n in data.pop("nodes"):
        if n.get("source") not in ("tracker", "temporal_memory"):
            raise ValueError(
                "runtime nodes must have non-privileged perception sources"
            )
        n = dict(
            n,
            box=tuple(n["box"]),
            bounds={k: tuple(v) for k, v in n["bounds"].items()},
            ground=None if n["ground"] is None else tuple(n["ground"]),
            velocity=None if n["velocity"] is None else tuple(n["velocity"]),
        )
        nodes.append(Node(**n))
    relations = []
    for r in data.pop("relations"):
        if r.get("source") not in (
            "geometry",
            "tracker",
            "temporal_memory",
            "task_rule",
        ):
            raise ValueError("runtime relation has a privileged or unknown source")
        relations.append(
            Relation(
                **dict(
                    r,
                    evidence=tuple(r["evidence"]),
                    bounds=None if r["bounds"] is None else tuple(r["bounds"]),
                )
            )
        )
    raw_agent = data.pop("agent")
    agent = None
    if raw_agent is not None:
        agent = Agent(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in raw_agent.items()}
        )
    return Graph(**data, agent=agent, nodes=tuple(nodes), relations=tuple(relations))


def save_graph(path, graph: Graph):
    _write(path, graph_dict(graph))


def load_graph(path):
    return graph_from_dict(_read(path, "graph"))
