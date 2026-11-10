"""Build probabilistic scene graphs from flat tracker snapshots."""

from collections import deque
from dataclasses import dataclass, replace
import math

from perception.types import Frame, Track, Node, Graph, Relation, VISIBLE
from perception.ontology import Ontology
from perception.relations import (
    SceneGraphConfig,
    RelationContext,
    ground_position,
    infer,
)

ABOUT_A_HIDDEN_SUBJECT = ("last_seen_behind", "likely_occluder")


@dataclass
class _Edge:
    relation: Relation
    first_frame: int
    last_fresh: int
    last_emitted: int


class SceneGraphBuilder:
    def __init__(self, config: SceneGraphConfig, ontology: Ontology):
        config.validate()
        self.config = config
        self.ontology = ontology
        members = {}
        for mapping in ontology.simulator_mappings:
            members.setdefault(mapping.semantic_class, []).append(
                mapping.functional_types
            )
        self._type_fractions = {
            (cls, name): sum(name in types for types in group) / len(group)
            for cls, group in members.items()
            for name in ontology.functional_names
        }
        self._reset(None)

    def _reset(self, episode):
        self._episode = episode
        self._edges = {}
        self._distances = {}
        self._was_visible = {}
        self._last_seen = {}
        self._last_index = -1
        self._last_time = -1.0
        self._last_macro = None
        self._history = deque(maxlen=self.config.history_length)

    def history(self, *, macro_only=False):
        return [g for g in self._history if not macro_only or g.macro_step]

    def update(self, frame: Frame, tracks: list[Track], *, macro_step=None) -> Graph:
        if frame.episode != self._episode:
            self._reset(frame.episode)
        if frame.index <= self._last_index or frame.time <= self._last_time:
            raise ValueError("graph frames must strictly increase within an episode")
        ids = [t.id for t in tracks]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate track IDs")
        height, width = frame.image.shape[:2]
        active = [t for t in tracks if t.lifecycle != "archived"]
        nodes = tuple(self._node(t, width, height) for t in active)
        context = RelationContext(frame, nodes, {t.id: t for t in active})
        relations = self._with_ages(
            infer(self, context), {n.id: n for n in nodes}, frame.index
        )
        if macro_step is None:
            macro_step = (
                self._last_macro is None
                or frame.index - self._last_macro >= self.config.macro_every_frames
            )
        if macro_step:
            self._last_macro = frame.index
        graph = Graph(
            frame.episode,
            frame.index,
            frame.time,
            frame.agent,
            nodes,
            tuple(relations),
            macro_step,
        )
        self._history.append(graph)
        self._last_index, self._last_time = frame.index, frame.time
        return graph

    def _node(self, track, width, height):
        c = self.config
        ground = ground_position(track.box, width, height, c)
        distance = math.hypot(*ground) if ground is not None else None
        known = 1.0 - track.unknown
        functions, bounds = {}, {}
        for name in sorted(self.ontology.functional_names):
            lower = sum(
                p * self._type_fractions.get((label, name), 0.0)
                for label, p in track.scores.items()
            )
            if lower > 0:
                functions[name] = (
                    min(lower / known, 1.0) if known >= c.min_known_class_mass else None
                )
                bounds[name] = (lower, min(lower + track.unknown, 1.0))
        if distance is not None:
            bounds["distance"] = (
                distance * (1 - c.depth_relative_error),
                distance * (1 + c.depth_relative_error),
            )
        return Node(
            id=track.id,
            scores=dict(track.scores),
            unknown=track.unknown,
            functions=functions,
            box=track.box,
            visibility=track.visibility,
            existence=track.existence,
            confidence=track.existence,
            source="tracker" if track.visibility in VISIBLE else "temporal_memory",
            last_seen=track.last_seen,
            last_seen_time=track.last_seen_time,
            age=track.age,
            detector_id=track.detector_id,
            bearing=math.degrees(
                math.atan2(
                    (track.box[0] + track.box[2]) / 2 - c.camera_cx_fraction * width,
                    c.camera_focal_fraction * width,
                )
            ),
            distance=distance,
            ground=ground,
            velocity=track.velocity,
            bounds=bounds,
        )

    def _with_ages(
        self, fresh: list[Relation], views: dict[str, Node], index: int
    ) -> list[Relation]:
        out = []
        seen = set()
        for relation in fresh:
            key = _key(relation)
            seen.add(key)
            edge = self._edges.get(key)
            if edge is None or edge.last_emitted != index - 1:
                edge = self._edges[key] = _Edge(relation, index, index, index)
            edge.relation, edge.last_fresh, edge.last_emitted = relation, index, index
            out.append(replace(relation, age=index - edge.first_frame))
        for key, edge in list(self._edges.items()):
            if key in seen:
                continue
            relation = edge.relation
            stale = index - edge.last_fresh
            subject, obj = views.get(relation.subject), views.get(relation.target or "")
            carry = (
                edge.last_emitted == index - 1
                and not (
                    relation.predicate in ABOUT_A_HIDDEN_SUBJECT
                    and subject is not None
                    and (subject.visibility in VISIBLE)
                )
                and relation.target is not None
                and subject is not None
                and obj is not None
                and "terminated" not in (subject.visibility, obj.visibility)
                and not (
                    (subject.visibility in VISIBLE) and (obj.visibility in VISIBLE)
                )
                and stale <= self.config.ttl(relation.predicate)
            )
            decay = (
                1.0
                if relation.predicate == "last_seen_behind"
                else self.config.stale_decay**stale
            )
            probability = relation.probability * decay
            if not carry or probability < self.config.min_relation_probability:
                del self._edges[key]
                continue
            edge.last_emitted = index
            out.append(
                replace(
                    relation,
                    probability=probability,
                    age=index - edge.first_frame,
                    evidence=(*relation.evidence, f"stale_frames={stale}"),
                )
            )
        return sorted(
            out,
            key=lambda r: (
                r.predicate,
                r.subject,
                r.target or "",
            ),
        )


def _key(relation):
    return relation.subject, relation.predicate, relation.target
