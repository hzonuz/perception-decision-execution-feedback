import unittest
from unittest.mock import patch

import numpy as np

from perception.types import Detection
from skills.env import ROOT
from skills.tasks import SETTLE, TASKS
from tests.unit.test_execution import Steps


class SkillHandoffTests(unittest.TestCase):
    def test_rotate_then_interact_preserves_identity_and_duration(self):
        from decision.env import ATOMS, SKILLS, DecisionEnv
        from decision.ndnf import NDNFPPO

        if not all(list((ROOT / "runs/skills" / n).glob("*/policy.pt")) for n in TASKS):
            self.skipTest("local skill checkpoints absent")
        goal = Detection("goal", (40, 30, 60, 60), {"GoodGoal": 1.0}, 0.0, 1.0)
        initial, empty = SETTLE + 1, Steps(size=0)
        with patch("skills.env.AnimalAIEnvironment") as launch, patch("skills.env.YoloDetector") as detector:
            unity = launch.return_value
            unity.behavior_specs = {"agent": None}
            unity.get_steps.side_effect = (
                [(Steps(), empty)] * initial + [(Steps(-0.01), empty)] * 2 + [(empty, Steps(0.99))]
            )
            detector.return_value.detect.side_effect = [[]] * initial + [[goal], [goal], []]
            env = DecisionEnv(port=5050)
            self.addCleanup(env.close)
            selector = NDNFPPO(len(ATOMS), len(SKILLS), 4, updates=1)
            atoms, mask = env.reset({"path": "unused", "total": 1.0})
            for name, duration in (("rotate", 1), ("interact", 2)):
                # Force an available skill, independent of the untrained selector's weights.
                allowed = mask & np.array([s == name for s in SKILLS])
                self.assertTrue(allowed.any())
                action = selector.act(atoms, allowed)
                next_atoms, mask, feedback, done, info = env.run(action)
                self.assertEqual((info["skill"], info["duration"]), (name, duration))
                self.assertEqual(done, name == "interact")
                selector.observe(atoms, action, feedback, done, duration=info["duration"])
                atoms = next_atoms

            self.assertEqual(env.t, 3)
            self.assertTrue(env.done)
            self.assertTrue(info["solved"])
            self.assertEqual(unity.step.call_count, SETTLE + 3)
            history = env.builder.history()
            self.assertEqual([g.index for g in history], list(range(initial + 3)))
            seen, followed, collected = (g.nodes[0] for g in history[-3:])
            self.assertEqual(seen.id, followed.id)
            self.assertEqual((collected.id, collected.visibility), (seen.id, "terminated"))

            unity.get_steps.side_effect = [(Steps(), empty)] * initial
            detector.return_value.detect.side_effect = [[]] * initial
            env.reset({"path": "next", "total": 1.0})
            self.assertEqual((env.t, env.decisions, env.collected, env.done), (0, 0, 0.0, False))
            self.assertEqual(env.state["t"], 0)
