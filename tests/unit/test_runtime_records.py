import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from perception.types import Frame, Relation, Detection
from perception.io import graph_dict, graph_from_dict, save_graph, load_graph
from perception.scene_graph import SceneGraphBuilder, SceneGraphConfig
from perception.tracking import Tracker, TrackerConfig
from perception.ontology import load_ontology

ROOT = Path(__file__).resolve().parents[2]


class RuntimeRecordsTests(unittest.TestCase):
    def setUp(self):
        ontology = load_ontology(ROOT / "configs/ontology.json")
        self.tracker = Tracker(
            TrackerConfig.from_json_file(ROOT / "configs/tracker.json"), ontology
        )
        self.builder = SceneGraphBuilder(
            SceneGraphConfig.from_json_file(ROOT / "configs/scene_graph.json"), ontology
        )
        self.image = np.full((256, 256, 3), 100, np.uint8)

    def frame(self, index, episode="test"):
        return Frame(episode, index, index * 0.06, self.image)

    def test_snapshot_independence_roundtrip_and_episode_reset(self):
        objects = [Detection("d", (20, 140, 60, 200), {"GoodGoal": 0.9}, 0.1, 0.9)]
        first = self.frame(0)
        tracks = self.tracker.update(first, objects)
        graph = self.builder.update(first, tracks)
        before = json.dumps(graph_dict(graph))
        later = self.frame(1)
        self.builder.update(later, self.tracker.update(later, []))
        self.assertEqual(json.dumps(graph_dict(graph)), before)
        self.assertEqual(tracks[0].visibility, "visible")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph.json"
            save_graph(path, graph)
            self.assertEqual(load_graph(path), graph)
        fresh = self.frame(0, "next")
        next_graph = self.builder.update(fresh, self.tracker.update(fresh, []))
        self.assertEqual(next_graph.nodes, ())
        self.assertEqual(self.builder.history(), [next_graph])

    def test_empty_graph_and_invalid_references(self):
        frame = self.frame(0)
        graph = self.builder.update(frame, [])
        self.assertEqual(graph_from_dict(graph_dict(graph)), graph)
        with self.assertRaises(ValueError):
            replace(
                graph,
                relations=(
                    Relation("agent", "near", "missing", None, 0.5, "geometry", 0, 0),
                ),
            )
        with self.assertRaises(ValueError):
            self.builder.update(frame, [])

    def test_privileged_and_unknown_fields_are_rejected_on_read(self):
        frame = self.frame(0)
        graph = self.builder.update(
            frame,
            self.tracker.update(
                frame, [Detection("d", (20, 140, 60, 200), {"Wall": 0.9}, 0.1, 0.9)]
            ),
        )
        raw = graph_dict(graph)
        raw["nodes"][0]["source"] = "simulator_oracle"
        with self.assertRaises(ValueError):
            graph_from_dict(raw)
        raw = graph_dict(graph)
        raw["nodes"][0]["exact_simulator_class"] = "Wall"
        with self.assertRaises((TypeError, ValueError)):
            graph_from_dict(raw)
