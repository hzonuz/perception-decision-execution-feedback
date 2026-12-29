import random
import subprocess
import sys
import unittest
from dataclasses import replace

import numpy as np

from perception.types import Agent, Graph, Node
from skills.env import MIRRORED, SkillEnv, observation, observation_names
from skills.tasks import TASKS, to_yaml


def node(name, label, box, visibility="visible"):
    return Node(id=name, scores={label: 0.9}, unknown=0.1, functions={}, box=box, visibility=visibility,
                existence=0.9, confidence=0.9, source="tracker", last_seen=0, last_seen_time=0.0, age=1)


class SkillTests(unittest.TestCase):
    def test_nine_dua_macro_actions(self):
        self.assertEqual(
            sorted(TASKS), sorted("rotate observe climb collect interact explore balance avoid drop".split())
        )

    def test_arenas_are_valid_and_test_set_is_held_out(self):
        for name, task in TASKS.items():
            for level in range(task["levels"]):
                texts = {}
                for split in ("train", "test"):
                    arena = task["arena"](level, random.Random(f"{name}/{split}/{level}/0"))
                    texts[split] = to_yaml(arena["items"], task["horizon"])
                    self.assertEqual(arena["items"][0]["name"], "Agent")
                    self.assertNotIn("rotations: [-", texts[split])  # negative means "random" to Animal-AI
                    for item in arena["items"]:
                        x, y, z = item["position"]
                        self.assertTrue(0 < x < 40 and 0 <= y < 10 and 0 < z < 40, (name, level, item))
                self.assertNotEqual(texts["train"], texts["test"], (name, level))

    def test_observation_reads_slots_relations_and_own_senses(self):
        graph = Graph("e", 0, 0.0, Agent(velocity=(0.0, 1.0, 5.0)), (
            node("far_left", "GoodGoal", (0, 100, 64, 128), "out_of_view"),
            node("near_right", "GoodGoal", (192, 100, 256, 200)),
            node("ramp", "Ramp", (0, 0, 10, 10)),
        ), ())
        image = np.zeros((256, 256, 3), np.uint8)
        obs = observation(graph, image, ("goal", "goal", "danger"), ("more_goals_left",), 3)
        expected = [1, 0.75, 200 / 256, 0.25, 100 / 256,   # visible goal first
                    0.5, -0.75, 0.5, 0.25, 28 / 256,        # then the remembered one
                    0, 0, 0, 0, 0,                          # no danger in the graph
                    0,                                      # relation absent, never asserted
                    0, 0.1, 0.5, 0.2]                       # velocity / 10, turn / 15
        np.testing.assert_allclose(obs, expected, atol=1e-6)
        self.assertEqual(len(observation(graph, image, ("goal",), (), None)), 8)  # no turn input
        for task in TASKS.values():
            self.assertEqual(len(observation_names(task)),
                             5 * len(task["slots"]) + len(task["relations"]) + 3 + task["turn"])

    def test_lost_hazards_remain_available_to_avoid_while_believed(self):
        danger = node("zone", "DeathZone", (0, 10, 60, 70), "lost")
        goal = node("goal", "GoodGoal", (10, 20, 30, 40), "lost")
        graph = Graph("test", 0, 0.0, Agent(velocity=(0, 0, 0)), (danger, goal), ())
        image = np.zeros((100, 100, 3), np.uint8)
        obs = observation(graph, image, ("goal", "danger"), (), None)
        self.assertEqual((obs[0], obs[5]), (0, 0.5))
        graph = replace(graph, nodes=(replace(danger, existence=0.49), goal))
        self.assertEqual(observation(graph, image, ("danger",), (), None)[0], 0)

    def test_mirroring_puts_the_key_object_on_the_right_and_stays_decided(self):
        env = SkillEnv.__new__(SkillEnv)  # no simulator needed for the bookkeeping
        env.task, env.tail, env.flip = {"mirror": 1, "slots": ("goal", "danger"), "turn": True}, 4, 0
        seen_left = np.array([1, 0.2, 0.5, 0.1, 0.1,  1, -0.6, 0.5, 0.3, 0.1,  0.3, 0, 0.5, 0.4], np.float32)
        out = env._canonical(seen_left.copy())
        self.assertEqual(env.flip, -1)
        np.testing.assert_allclose(out[[1, 6, 10, 13]], [-0.2, 0.6, -0.3, -0.4])  # x, x, sideways speed, turn
        np.testing.assert_allclose(out[[0, 2, 11, 12]], seen_left[[0, 2, 11, 12]])  # the rest untouched
        later = seen_left.copy()
        later[6] = 0.9  # the object drifts to the other side: the episode stays mirrored
        self.assertAlmostEqual(float(env._canonical(later)[6]), -0.9, places=6)
        self.assertEqual(MIRRORED["forward_left"], "forward_right")

    def test_skills_never_load_privileged_code(self):
        code = ("import sys; import skills.env, skills.tasks, skills.algos; assert not any(k.startswith("
                "('perception.privileged_capture', 'perception.dataset', 'perception.curriculum')) for k in sys.modules)")
        subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
