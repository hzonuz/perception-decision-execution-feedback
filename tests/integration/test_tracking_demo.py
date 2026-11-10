"""The trained checkpoint on a held-out recorded episode; no oracle input."""

import itertools
import time
import unittest
from pathlib import Path
from perception.sources import prerecorded_frames
from perception.tracking import Tracker, TrackerConfig
from perception.ontology import load_ontology

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "runs/detector/notebook_yolo26n_seg/weights/best.pt"
EPISODE = ROOT / "captures/curriculum_run/rgb/curriculum-0108"


@unittest.skipUnless(
    WEIGHTS.is_file() and EPISODE.is_dir(), "trained weights or capture absent"
)
class AnimalAITrackingDemo(unittest.TestCase):
    def test_detect_and_track_a_captured_episode(self):
        from perception.yolo import YoloDetector

        detector = YoloDetector(WEIGHTS, deterministic=True)
        tracker = Tracker(
            TrackerConfig.from_json_file(ROOT / "configs/tracker.json"),
            load_ontology(ROOT / "configs/ontology.json"),
        )
        frames = []
        for frame in itertools.islice(prerecorded_frames(EPISODE), 120):
            detections = detector.detect(frame.image)
            frames.append(tracker.update(frame, detections))
        self.assertEqual(len(frames), 120)
        self.assertTrue(
            any(
                t.lifecycle == "reappeared" and t.hits >= 10
                for tracks in frames
                for t in tracks
            )
        )
        lifetimes = {}
        for tracks in frames:
            for t in tracks:
                lifetimes[t.id] = lifetimes.get(t.id, 0) + 1
        self.assertGreaterEqual(max(lifetimes.values()), 60)
        states = {t.visibility for tracks in frames for t in tracks}
        self.assertTrue({"visible", "out_of_view", "lost"} <= states)
