from __future__ import annotations
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
from perception.types import Frame, Detection
from perception.yolo import build_detections, detection_from_result
from perception.sources import prerecorded_frames, live_frames
from perception.io import save_detections, load_detections


class DetectionTests(unittest.TestCase):
    def test_overlap_and_unknown_mass(self):
        mask = np.ones((8, 8), bool)
        result = build_detections(
            8,
            8,
            [
                ((0, 0, 8, 8), {"Wall": 0.7, "GoodGoal": 0.7}, mask),
                ((0, 0, 8, 8), {"Wall": 0.2}, mask),
            ],
        )
        self.assertEqual(result[0].scores, {"Wall": 0.5, "GoodGoal": 0.5})
        self.assertEqual(result[0].unknown, 0)
        self.assertTrue(result[0].mask.all())
        self.assertIsNone(result[1].mask)

    def test_degenerate_and_clipped_boxes(self):
        result = build_detections(
            8,
            8,
            [
                ((-2, -3, 10, 12), {"Wall": 0.8}, None),
                ((3, 3, 3, 5), {"Wall": 0.8}, None),
            ],
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].box, (0, 0, 8, 8))

    def test_same_anchor_rows_fold_into_one_multiclass_object(self):
        result = SimpleNamespace(
            orig_shape=(8, 8),
            names={0: "Wall", 1: "GoodGoal"},
            boxes=SimpleNamespace(
                xyxy=np.array([[1, 1, 7, 7], [1, 1, 7, 7]]),
                conf=np.array([0.6, 0.3]),
                cls=np.array([0, 1]),
            ),
            masks=None,
        )
        objects = detection_from_result(result)
        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0].scores, {"Wall": 0.6, "GoodGoal": 0.3})
        self.assertAlmostEqual(objects[0].unknown, 0.1)

    def test_saved_masks_round_trip_and_refuse_overwrite(self):
        frame = Frame("test", 0, 0, np.zeros((8, 8, 3), np.uint8))
        objects = build_detections(
            8, 8, [((1, 1, 7, 7), {"Wall": 0.8}, np.ones((8, 8), bool))]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "detections.json"
            save_detections(path, frame, objects)
            metadata, loaded = load_detections(path)
            self.assertEqual(metadata, {"episode": "test", "index": 0, "time": 0})
            self.assertEqual(loaded, objects)
            np.testing.assert_array_equal(loaded[0].mask, objects[0].mask)
            with self.assertRaises(FileExistsError):
                save_detections(path, frame, objects)
            data = json.loads(path.read_text())
            data["objects"][0]["mask"] = "../outside.png"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_detections(path)

    def test_invalid_frames_and_probabilities(self):
        with self.assertRaises(ValueError):
            Frame("test", 0, 0, np.zeros((8, 8), np.uint8))
        with self.assertRaises(ValueError):
            Detection("d", (1, 1, 3, 3), {"Wall": float("nan")}, 0, 0.9)
        with self.assertRaises(ValueError):
            Detection("d", (1, 1, 3, 3), {"Wall": 0.9}, 0.2, 0.9)

    def test_runtime_never_loads_privileged_code(self):
        code = "import sys; import perception.yolo, perception.tracking, perception.scene_graph, perception.sources, perception.io; assert not any(k.startswith(('perception.privileged_capture', 'perception.dataset')) for k in sys.modules)"
        subprocess.run([sys.executable, "-c", code], check=True)


class SourceTests(unittest.TestCase):
    def test_prerecorded_order_and_rgb(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, value in [("002.png", 200), ("001.png", 50)]:
                Image.fromarray(np.full((8, 8, 3), value, np.uint8)).save(
                    Path(tmp) / name
                )
            frames = list(prerecorded_frames(tmp))
            self.assertEqual([f.index for f in frames], [0, 1])
            self.assertEqual([int(f.image[0, 0, 0]) for f in frames], [50, 200])

    def test_live_parse_and_terminal(self):
        frames = list(live_frames(FakeEnv(3), max_steps=5))
        self.assertTrue(frames)
        self.assertEqual(frames[0].image.shape, (8, 8, 3))
        self.assertIsNone(frames[0].agent.action)

    def test_live_parse_accepts_channel_first_camera(self):
        from perception.sources import _parse_observation

        camera = np.zeros((1, 3, 8, 6), np.float32)
        camera[0, 0] = 1.0  # red channel
        image, _ = _parse_observation([camera, np.zeros((1, 7), np.float32)], None)
        self.assertEqual(image.shape, (8, 6, 3))
        self.assertEqual(image[0, 0].tolist(), [255, 0, 0])


class FakeEnv:
    behavior_specs = {"AnimalAI?team=0": None}

    def __init__(self, steps_until_terminal: int) -> None:
        self.limit = steps_until_terminal
        self.step_count = 0
        self.resets = 0

    def reset(self) -> None:
        self.step_count = 0
        self.resets += 1

    def get_steps(self, behavior: str):
        obs = [
            np.full((1, 8, 8, 3), 0.5, np.float32),
            np.array(
                [[1.0, 0.0, 0.0, 0.1 * self.step_count, 20.0, 0.0, 20.0]], np.float32
            ),
        ]
        present, empty = _Steps(obs, 1), _Steps(obs, 0)
        return (empty, present) if self.step_count >= self.limit else (present, empty)

    def set_actions(self, behavior: str, action) -> None:
        self.last_action = action

    def step(self) -> None:
        self.step_count += 1


class _Steps(SimpleNamespace):
    def __init__(self, obs, count: int) -> None:
        super().__init__(obs=obs, count=count)

    def __len__(self) -> int:
        return self.count


if __name__ == "__main__":
    unittest.main()


class TrainedModelRegressionTests(unittest.TestCase):
    def test_checkpoint_checksums_and_original_predictions(self):
        import hashlib
        from perception.yolo import YoloDetector

        root = Path(__file__).resolve().parents[2]
        baseline = json.loads(
            (root / "tests/fixtures/yolo_regression.json").read_text()
        )
        if not all((root / name).is_file() for name in baseline["weights"]):
            self.skipTest("local trained checkpoints are absent")
        for name, expected in baseline["weights"].items():
            self.assertEqual(
                hashlib.sha256((root / name).read_bytes()).hexdigest(), expected
            )
        episode = root / "captures/curriculum_run/rgb" / baseline["episode"]
        if not episode.is_dir():
            self.skipTest("regression capture is absent")
        import itertools

        frames = list(
            itertools.islice(prerecorded_frames(episode), len(baseline["frames"]))
        )
        model = YoloDetector(
            root / "runs/detector/notebook_yolo26n_seg/weights/best.pt",
            deterministic=True,
        )
        predictions = model.detect_batch([f.image for f in frames])
        for expected, objects in zip(baseline["frames"], predictions, strict=True):
            actual = []
            for d in objects:
                actual.append(
                    {
                        "box": list(d.box),
                        "scores": d.scores,
                        "unknown": d.unknown,
                        "confidence": d.confidence,
                        "mask_hash": (
                            None
                            if d.mask is None
                            else hashlib.sha256(d.mask.tobytes()).hexdigest()
                        ),
                    }
                )
            self.assertEqual(actual, expected)


class RecordedSensorTests(unittest.TestCase):
    def test_replay_sensor_metadata_and_privileged_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode = root / "episode"
            episode.mkdir()
            Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(episode / "000003.png")
            record = {
                "schema_version": "1.0.0",
                "stamp": {
                    "episode_id": "recorded",
                    "frame_index": 3,
                    "timestamp_seconds": 0.18,
                },
                "rgb": {"path": "rgb/episode/000003.png", "width": 8, "height": 8},
                "source": {"source": "sensor", "privileged": False},
                "agent": {
                    "world_position": None,
                    "velocity": {"x": 1, "y": 0, "z": 0},
                    "recent_action": {"forward": 1, "rotate": 2},
                    "health": 0.5,
                },
            }
            path = root / "observations.jsonl"
            path.write_text(json.dumps(record) + "\n")
            frame = next(prerecorded_frames(episode, observations=path))
            self.assertEqual(
                (frame.episode, frame.index, frame.time), ("recorded", 3, 0.18)
            )
            self.assertEqual(frame.agent.action, (1, 2))
            self.assertEqual(frame.agent.velocity, (1, 0, 0))
            record["source"] = {"source": "simulator_oracle", "privileged": False}
            path.write_text(json.dumps(record) + "\n")
            with self.assertRaises(ValueError):
                list(prerecorded_frames(episode, observations=path))
