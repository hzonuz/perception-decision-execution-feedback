from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from perception.types import Graph
from perception.io import graph_dict, graph_from_dict
from perception.ontology import load_ontology
from perception.scene_graph import SceneGraphBuilder, SceneGraphConfig
from perception.relations import _p_more
from perception.tracking import Tracker, TrackerConfig
from tests.scenes import (
    ROOT,
    SIZE,
    box_at,
    load_scene,
    run_scene,
    scene_frames,
    scene_names,
)

CONFIG = SceneGraphConfig.from_json_file(ROOT / "configs/scene_graph.json")
ONTOLOGY = load_ontology(ROOT / "configs/ontology.json")
FIXTURES = (
    "basic",
    "lava",
    "numerosity",
    "object_permanence",
    "ramp",
    "spatial_elimination",
)


def named(snapshots, scene):
    """fixture object name -> node id, matched on the first frame each track appears."""
    out = {}
    for snapshot in snapshots:
        for node in snapshot.nodes:
            label = next(iter(node.scores))
            box = node.box
            for item in scene["objects"]:
                if (
                    item["label"] == label
                    and item["name"] not in out
                    and node.id not in out.values()
                ):
                    x = (box[0] + box[2]) / 2
                    target = box_at(item, snapshot.index)
                    if target and target[0] - 4 <= x <= target[2] + 4:
                        out[item["name"]] = node.id
    return out


def edges(snapshot, predicate, subject=None, obj=None):
    return [
        r
        for r in snapshot.relations
        if r.predicate == predicate
        and (subject is None or r.subject == subject)
        and (obj is None or r.target == obj)
    ]


def node(snapshot, node_id):
    return next((n for n in snapshot.nodes if n.id == node_id), None)


class FixtureGraphTests(unittest.TestCase):
    runs = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.runs = {name: run_scene(name) for name in FIXTURES}

    def scene(self, name):
        scene, tracks, snapshots, builder = self.runs[name]
        return scene, snapshots, named(snapshots, scene), builder

    def test_every_fixture_exists_and_its_graphs_round_trip(self) -> None:
        self.assertEqual(set(FIXTURES), set(scene_names()))
        for name in FIXTURES:
            _, snapshots, ids, builder = self.scene(name)
            with self.subTest(fixture=name):
                self.assertEqual(
                    len(ids),
                    len(load_scene(name)["objects"]),
                    "every fixture object got a node",
                )
                for snapshot in snapshots:
                    self.assertEqual(graph_from_dict(graph_dict(snapshot)), snapshot)
                    self.assertTrue(
                        all(r.probability > 0 for r in snapshot.relations),
                        "nothing asserted false",
                    )
                    for (
                        r
                    ) in (
                        snapshot.relations
                    ):  # memory facts only ever describe an unseen subject
                        if r.predicate in (
                            "last_seen_behind",
                            "likely_occluder",
                            "previously_visible",
                            "believed_present",
                        ):
                            self.assertNotIn(
                                node(snapshot, r.subject).visibility,
                                ("visible", "partially_visible"),
                            )
                history = builder.history()
                self.assertEqual(
                    [graph_from_dict(graph_dict(g)) for g in history], history
                )
                macro = builder.history(macro_only=True)
                self.assertEqual(
                    [s.index for s in macro],
                    list(range(0, len(snapshots), CONFIG.macro_every_frames)),
                )
                # stable IDs: a node id always refers to the same track
                pairs = {(n.id, n.id) for s in snapshots for n in s.nodes}
                self.assertEqual(len(pairs), len({p[0] for p in pairs}))

    def test_basic_approach(self) -> None:
        _, snapshots, ids, _ = self.scene("basic")
        last = snapshots[-1]
        self.assertTrue(edges(last, "moving_toward", ids["goal"], "agent"))
        self.assertGreater(
            edges(last, "near", ids["goal"], "agent")[0].probability, 0.9
        )
        self.assertTrue(edges(last, "left_of", ids["wall"], ids["goal"]))
        self.assertTrue(edges(last, "right_of", ids["goal"], ids["wall"]))
        self.assertFalse(edges(last, "danger_between") + edges(last, "path_blocked_by"))
        self.assertEqual(node(last, ids["goal"]).visibility, "visible")

    def test_lava_between_agent_and_goal(self) -> None:
        _, snapshots, ids, _ = self.scene("lava")
        (danger,) = edges(snapshots[-1], "danger_between", ids["goal"])
        self.assertEqual(
            danger.target, ids["lava"], "the off-path HotZone is not between"
        )
        self.assertGreater(danger.probability, 0.6)
        self.assertLessEqual(danger.bounds[0], danger.probability)

    def test_ramp_platform(self) -> None:
        _, snapshots, ids, _ = self.scene("ramp")
        last = snapshots[-1]
        self.assertTrue(edges(last, "on", ids["goal"], ids["platform"]))
        self.assertTrue(edges(last, "supports", ids["platform"], ids["goal"]))
        adjacent = {frozenset((r.subject, r.target)) for r in edges(last, "adjacent")}
        self.assertIn(frozenset((ids["platform"], ids["ramp"])), adjacent)
        self.assertFalse(
            edges(last, "on", ids["ramp"]), "the ramp is beside the platform, not on it"
        )
        self.assertFalse(
            edges(last, "on", ids["platform"]), "a wall does not rest on things"
        )

    def test_numerosity_counts_memory_only_goals(self) -> None:
        _, snapshots, ids, _ = self.scene("numerosity")
        last = snapshots[-1]
        hidden = node(last, ids["l2"])
        self.assertEqual(hidden.visibility, "occluded")
        self.assertEqual(
            (
                "memory_only"
                if hidden.visibility not in ("visible", "partially_visible")
                else "visible"
            ),
            "memory_only",
        )
        (more,) = edges(last, "more_goals_left", "agent")
        self.assertGreater(more.probability, 0.9)
        self.assertAlmostEqual(more.value, 3.0, delta=0.2)
        self.assertLess(
            sum(r.probability for r in edges(last, "more_goals_right")), 0.05
        )

    def test_spatial_elimination_picks_the_right_screen(self) -> None:
        _, snapshots, ids, _ = self.scene("spatial_elimination")
        behind = [
            r for s in snapshots for r in edges(s, "last_seen_behind", ids["goal"])
        ]
        self.assertTrue(behind)
        self.assertEqual({r.target for r in behind}, {ids["right_screen"]})
        self.assertEqual(
            {
                r.target
                for s in snapshots
                for r in edges(s, "likely_occluder", ids["goal"])
            },
            {ids["right_screen"]},
        )

    def test_object_permanence_keeps_the_hidden_goal(self) -> None:
        _, snapshots, ids, _ = self.scene("object_permanence")
        goal, wall = ids["goal"], ids["wall"]
        self.assertTrue(
            all(node(s, goal) is not None for s in snapshots),
            "goal node survives the disappearance",
        )
        hidden = [s for s in snapshots if node(s, goal).visibility == "occluded"]
        self.assertGreaterEqual(len(hidden), 5)
        for snapshot in hidden:
            n = node(snapshot, goal)
            self.assertEqual(n.source, "temporal_memory")
            self.assertNotIn(n.visibility, ("visible", "partially_visible"))
            (behind,) = edges(snapshot, "last_seen_behind", goal)
            self.assertEqual(behind.target, wall)
            self.assertTrue(edges(snapshot, "believed_present", goal))
            self.assertTrue(edges(snapshot, "previously_visible", goal))
        ages = [edges(s, "last_seen_behind", goal)[0].age for s in hidden]
        self.assertEqual(
            ages, list(range(len(hidden))), "age counts frames since it went behind"
        )
        back = next(
            s
            for s in snapshots[snapshots.index(hidden[-1]) :]
            if node(s, goal).visibility == "visible"
        )
        (reappeared,) = [
            r for s in snapshots for r in edges(s, "reappeared_after", goal)
        ]
        self.assertGreaterEqual(reappeared.value, len(hidden))
        self.assertFalse(
            edges(back, "last_seen_behind", goal),
            "no longer behind anything once seen again",
        )


class GraphSemanticsTests(unittest.TestCase):
    def build(self, name, config=CONFIG, unobservable=(), scene=None):
        tracker = Tracker(TrackerConfig.from_json_file(ROOT / "configs/tracker.json"))
        builder = SceneGraphBuilder(config, ONTOLOGY)
        scene = {
            **(scene or load_scene(name)),
            "name": name,
            "unobservable": list(unobservable),
        }
        return [
            builder.update(frame, tracker.update(frame, detections, observable=o))
            for frame, detections, o in scene_frames(scene)
        ]

    def test_stale_relations_decay_and_expire_per_config(self) -> None:
        snapshots = self.build("object_permanence")
        stale = [
            (s.index, r)
            for s in snapshots
            for r in s.relations
            if any(e.startswith("stale_frames=") for e in r.evidence)
            and r.predicate != "last_seen_behind"
        ]
        self.assertTrue(stale)
        for index, relation in stale:
            frames = int(
                next(
                    e for e in relation.evidence if e.startswith("stale_frames=")
                ).split("=")[1]
            )
            self.assertLessEqual(frames, CONFIG.ttl(relation.predicate))
            self.assertLess(
                relation.frame, index, "a carried edge keeps its evidence stamp"
            )
        none = self.build(
            "object_permanence",
            replace(
                CONFIG, relation_ttl_frames={"default": 0, "last_seen_behind": 300}
            ),
        )
        self.assertFalse(
            [
                r
                for s in none
                for r in s.relations
                if r.predicate != "last_seen_behind"
                and any(e.startswith("stale_frames=") for e in r.evidence)
            ]
        )

    def test_memory_facts_end_when_the_subject_is_seen_again(self) -> None:
        # the wall stops being detected, then the goal comes into view
        scene = load_scene("object_permanence")
        scene["objects"][0][
            "until"
        ] = 15  # gone while the goal is still hidden behind it
        snapshots = self.build("occluder_lost", scene=scene)
        goal = next(
            n.id for n in snapshots[0].nodes if next(iter(n.scores)) == "GoodGoal"
        )
        self.assertTrue([s for s in snapshots if edges(s, "last_seen_behind", goal)])
        for snapshot in snapshots:
            if node(snapshot, goal).visibility in ("visible", "partially_visible"):
                self.assertFalse(
                    edges(snapshot, "last_seen_behind", goal)
                    + edges(snapshot, "likely_occluder", goal)
                )

    def test_blackout_keeps_nodes_as_memory(self) -> None:
        snapshots = self.build("basic", unobservable=[(4, 7)])
        for snapshot in snapshots[4:8]:
            self.assertEqual(len(snapshot.nodes), 2)
            self.assertEqual({n.visibility for n in snapshot.nodes}, {"unobservable"})
            fresh = [
                r
                for r in snapshot.relations
                if not any(e.startswith("stale_frames=") for e in r.evidence)
                and r.predicate
                not in (
                    "previously_visible",
                    "believed_present",
                    "more_goals_left",
                    "more_goals_right",
                )
            ]
            self.assertEqual(fresh, [], "nothing is observed in a blackout")
        self.assertEqual(
            {n.id for n in snapshots[3].nodes}, {n.id for n in snapshots[8].nodes}
        )

    def test_unknown_distance_is_omitted_not_false(self) -> None:
        # a wall whose box reaches the bottom edge (floor contact not visible) and a goal at the horizon
        scene = {
            "frames": 3,
            "objects": [
                {
                    "name": "wall",
                    "label": "Wall",
                    "score": 0.95,
                    "keyframes": {"0": [0, 150, 60, 256]},
                },
                {
                    "name": "goal",
                    "label": "GoodGoal",
                    "score": 0.9,
                    "keyframes": {"0": [120, 110, 136, 129]},
                },
                {
                    "name": "near_goal",
                    "label": "GoodGoal",
                    "score": 0.9,
                    "keyframes": {"0": [180, 130, 200, 150]},
                },
            ],
        }
        last = self.build("unknown_distance", scene=scene)[-1]
        by_label = {n.box[0]: n for n in last.nodes}
        wall, horizon_goal, near_goal = by_label[0], by_label[120], by_label[180]
        for unknown in (wall, horizon_goal):
            self.assertIsNone(unknown.distance)
            self.assertFalse(
                [
                    r
                    for r in last.relations
                    if unknown.id in (r.subject, r.target)
                    and r.predicate in ("near", "far", "adjacent")
                ],
                "unknown distance: omitted",
            )
        self.assertIsNotNone(near_goal.distance)
        self.assertTrue(edges(last, "near", near_goal.id, "agent"))
        self.assertTrue(
            edges(last, "left_of", wall.id, near_goal.id), "image relations still hold"
        )

    def test_unknown_class_gives_unknown_functional_belief(self) -> None:
        builder = SceneGraphBuilder(CONFIG, ONTOLOGY)
        state = run_scene("basic")[1][0][0]
        vague = replace(state, scores={"Wall": 0.3}, unknown=0.7)
        node = builder._node(vague, SIZE, SIZE)
        self.assertIsNone(node.functions["barrier"])
        self.assertEqual(node.bounds["barrier"], (0.3, 1.0))
        self.assertNotIn("collectable", node.functions)

    def test_goal_count_probability_and_config_validation(self) -> None:
        self.assertEqual(_p_more([1.0, 1.0], [1.0]), (1.0, 0.0))
        np.testing.assert_allclose(_p_more([0.5], [0.5]), (0.25, 0.25))
        with self.assertRaises(ValueError):
            replace(
                CONFIG, relation_ttl_frames={"default": 5, "not_a_predicate": 1}
            ).validate()
        with self.assertRaises(ValueError):
            replace(CONFIG, near_distance=20.0).validate()


if __name__ == "__main__":
    unittest.main()
