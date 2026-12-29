import ast
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from perception.tracking import Tracker
from perception.types import Agent, Detection, Frame, Graph, Node, Relation
from skills.algos import DQN, PPO, QTable
from skills.env import ROOT, TRACKER_CONFIG, SkillEnv, run_episode
from skills.execution import ACTIONS, SkillExecution, load_policy, observation, pickup_classes
from skills.tasks import TASKS, avoid_arena, avoid_distance, climb_arena, climb_signal

IMAGE = np.full((100, 100, 3), 127, np.uint8)


def node(key, label, x, y=60):
    return Node(key, {label: 1.0} if label else {}, float(not label), {}, (x - 5, 10, x + 5, y),
                "visible", 1.0, 1.0, "tracker", 0, 0.0, 1)


def graph(t, *nodes, vy=0, vz=0, episode="ep", relations=()):
    return Graph(episode, t, t * 0.06, Agent(velocity=(0, vy, vz)), nodes, relations)


def policy(action=0):
    agent = Mock()
    agent.act.return_value = action
    return agent


class ExecutionTests(unittest.TestCase):
    def test_macro_durations_rewards_and_handoff(self):
        call = SkillExecution("rotate", policy())
        self.assertEqual(call.step(graph(3), IMAGE), ACTIONS["left"])
        with self.assertRaises(ValueError):
            call.step(graph(3), IMAGE)
        with self.assertRaises(ValueError):
            call.step(graph(4, episode="other"), IMAGE)
        goal = node("green", "GoodGoal", 50)
        current = graph(4, goal)
        self.assertIsNone(call.step(current, IMAGE, reward=-0.1))
        self.assertEqual((call.reason, call.steps, call.reward), ("centred", 1, -0.1))
        with self.assertRaises(RuntimeError):
            call.step(graph(5), IMAGE)
        next_call = SkillExecution("interact", policy(), target_id="green")
        self.assertEqual(next_call.step(current, IMAGE), ACTIONS["forward"])
        self.assertIsNone(next_call.step(graph(5), IMAGE, reward=1.5, terminal=True))
        self.assertEqual((next_call.reason, next_call.steps, next_call.reward), ("terminal", 1, 1.5))

    def test_collect_horizon_and_net_reward(self):
        call = SkillExecution("collect", policy())
        for i in range(50):
            self.assertIsNotNone(call.step(graph(i), IMAGE, reward=0.9 if i == 8 else 0.0))
        self.assertIsNone(call.step(graph(50), IMAGE, reward=-0.2))
        self.assertEqual((call.reason, call.steps, call.gained), ("horizon", 50, 0.9))
        self.assertAlmostEqual(call.reward, 0.7)

    def test_interact_pins_target_and_does_not_redirect_to_another_goal(self):
        agent = policy()
        call = SkillExecution("interact", agent, target_id="far")
        near, far = node("near", "GoodGoal", 75, 80), node("far", "GoodGoal", 25)
        call.step(graph(0, near, far), IMAGE)
        self.assertAlmostEqual(agent.act.call_args.args[0][1], -0.5)
        self.assertIsNone(call.step(graph(1, near), IMAGE))
        self.assertEqual(call.reason, "target_lost")

    def test_mirroring_and_latching_reset_per_call(self):
        agent = policy(1)
        call = SkillExecution("avoid", agent)
        self.assertEqual(call.step(graph(0, node("hazard", "DeathZone", 20)), IMAGE), (1, 1))
        self.assertEqual(call.step(graph(1), IMAGE), (1, 1))
        self.assertAlmostEqual(agent.act.call_args.args[0][-1], -1 / 15)
        self.assertEqual(SkillExecution("avoid", agent).step(graph(1), IMAGE), (1, 2))
        left = Relation("agent", "more_goals_left", None, 3, 0.9, "task_rule", 0, 0.0)
        call = SkillExecution("drop", agent)
        call.step(graph(0, relations=(left,)), IMAGE)
        call.step(graph(1), IMAGE)
        np.testing.assert_allclose(agent.act.call_args.args[0][:2], [0.9, 0])
        SkillExecution("drop", agent, side="right").step(graph(2, relations=(left,)), IMAGE)
        np.testing.assert_allclose(agent.act.call_args.args[0][:2], [0, 1])

    def test_sensor_stops(self):
        goal = node("goal", "GoodGoal", 35)
        call = SkillExecution("explore", policy())
        for i, nodes in enumerate([(goal,), (), (goal,), (goal,)]):
            call.step(graph(i, *nodes), IMAGE)
        self.assertEqual((call.reason, call.steps), ("goal_visible", 3))
        for name, speeds, reason in [
            ("climb", [0, 9, -9, 0, 0, 0, 9, 0, 0, 0], "plateau"),
            ("balance", [0, -1, 0, -1, -1, -1, -1, -1], "fallen"),
            ("drop", [0, -3], "dropping"),
        ]:
            call = SkillExecution(name, policy())
            for i, vy in enumerate(speeds):
                call.step(graph(i, vy=vy), IMAGE)
            self.assertEqual((call.reason, call.steps), (reason, len(speeds) - 1))

    def test_climb_plateau_allows_a_hop_but_not_a_slide_or_a_fall(self):
        def play(velocities):
            call = SkillExecution("climb", policy())
            for i, (vy, vz) in enumerate(velocities):
                if call.reason is None:
                    call.step(graph(i, vy=vy, vz=vz), IMAGE)
            return call.reason, call.steps

        self.assertEqual(play([(0, 0), (12, 9), (-0.5, 9), (0, 8), (0, 5), (0, 3), (0, 0.5)]), ("plateau", 6))
        # A long landing at the crest is not a fall; dropping back to the start height is.
        self.assertEqual(play([(0, 0), (30, 9), *[(-1, 6)] * 6, (0, 0), (0, 0), (0, 0)]), ("plateau", 10))
        self.assertEqual(play([(0, 0), (30, 9), *[(-6, 6)] * 6]), ("fallen", 6))
        self.assertEqual(play([(0, 0), (12, 9), (0, 9), (0, 9), (0, 9), (0, 9)]), (None, 6))
        self.assertEqual(play([(0, 0), (12, 9), (-12, 9), (0, 0), (0, 0), (0, 0), (0, 0)]), (None, 7))

    def test_unknowns(self):
        obs = observation(graph(0, node("u", None, 20)), IMAGE, ("goal",), (), None)
        self.assertEqual(obs[0], 0)
        with self.assertRaisesRegex(ValueError, "velocity"):
            observation(Graph("e", 0, 0.0, None, (), ()), IMAGE, (), (), None)

    def test_saved_policies_when_available(self):
        for name, task in TASKS.items():
            with self.subTest(skill=name):
                if not list((ROOT / "runs/skills" / name).glob("*/policy.pt")):
                    self.skipTest("local skill checkpoint absent")
                call = SkillExecution(name, load_policy(name))
                self.assertIn(call.step(graph(0), IMAGE), {ACTIONS[a] for a in task["actions"]})

    def test_skill_notebooks_parse(self):
        paths = sorted((ROOT / "notebooks/skills").glob("*.ipynb"))
        self.assertEqual({p.stem[3:] for p in paths}, set(TASKS))
        for path in paths:
            for cell in json.loads(path.read_text())["cells"]:
                if cell["cell_type"] == "code":
                    ast.parse("".join(cell["source"]), filename=str(path))


class Steps:
    def __init__(self, reward=0.0, size=1):
        self.obs = [IMAGE[None], np.zeros((1, 7), np.float32)]
        self.reward = [reward] * size

    def __len__(self):
        return len(self.reward)


class EnvironmentTests(unittest.TestCase):
    def test_window_size_is_independent_of_policy_camera(self):
        with patch("skills.env.YoloDetector"):
            default = SkillEnv(TASKS["rotate"], port=5000)
            compact = SkillEnv(TASKS["rotate"], port=5000, large_window=False)
        self.assertTrue(default.launch["inference"])
        self.assertEqual(default.launch["resolution"], 256)
        self.assertEqual(compact.launch, {**default.launch, "inference": False})

    def test_one_pickup_cannot_terminate_a_second_missing_goal(self):
        tracker = Tracker(TRACKER_CONFIG, frozenset({"GoodGoalMulti"}))
        near = Detection("near", (10, 20, 60, 90), {"GoodGoalMulti": 1.0}, 0.0, 1.0)
        far = Detection("far", (75, 40, 85, 50), {"GoodGoalMulti": 1.0}, 0.0, 1.0)
        for t in range(3):
            tracker.update(Frame("e", t, t * 0.06, IMAGE), [near, far])
        tracker.update(Frame("e", 3, 0.18, IMAGE), [far])
        tracks = tracker.update(Frame("e", 4, 0.24, IMAGE), [], collected_classes=pickup_classes(1))
        self.assertEqual(tracks[0].visibility, "terminated")
        self.assertIsNone(tracks[1].termination_reason)

    def test_reward_retires_only_missing_goal_in_current_snapshot(self):
        near = Detection("near", (30, 65, 70, 100), {"GoodGoalMulti": 1.0}, 0.0, 1.0)
        far = Detection("far", (75, 40, 85, 50), {"GoodGoalMulti": 1.0}, 0.0, 1.0)
        empty = Steps(size=0)
        with patch("skills.env.AnimalAIEnvironment") as launch, patch("skills.env.YoloDetector") as detector:
            unity = launch.return_value
            unity.behavior_specs = {"a": None}
            unity.get_steps.side_effect = [(Steps(), empty)] * 3 + [(Steps(0.98), empty), (empty, Steps(-0.02))]
            detector.return_value.detect.side_effect = [[near, far]] * 3 + [[far], [far]]
            env = SkillEnv(TASKS["collect"], port=5000)
            result = run_episode(env, policy(), {"path": "unused", "level": 1}, learn=False, record=True)
            first, pickup, last = result["frames"]
            self.assertEqual(first["obs"][5], 1)
            self.assertEqual(pickup["obs"][5], 0)
            self.assertEqual(pickup["tracks"][0].termination_reason, "collected")
            self.assertEqual(pickup["graph"].nodes[0].visibility, "terminated")
            self.assertEqual([n.id for n in last["graph"].nodes], [first["tracks"][1].id])
            self.assertEqual(last["obs"][0], 1)
            self.assertEqual((result["success"], result["reason"], result["steps"]), (True, "terminal", 2))
            with self.assertRaises(RuntimeError):
                env.step(0)
            self.assertEqual(unity.step.call_count, 4)
            env.close()

    def test_settle_does_not_step_past_terminal(self):
        with patch("skills.env.AnimalAIEnvironment") as launch, patch("skills.env.YoloDetector"):
            unity = launch.return_value
            unity.behavior_specs = {"a": None}
            unity.get_steps.return_value = Steps(size=0), Steps(-1)
            env = SkillEnv(TASKS["observe"], port=5000)
            with self.assertRaisesRegex(RuntimeError, "ended"):
                env.reset({"path": "unused"})
            unity.step.assert_not_called()
            env.close()

    def test_climb_requires_platform_footprint(self):
        arena = climb_arena(2, random.Random(2))
        x, _, z = arena["items"][2]["position"]
        y, still = arena["height"] + 0.4, (0.0, 0.0, 0.0)
        before = {"position": (x, y, z - 5), "velocity": still}
        top = {"position": (x, y, z), "velocity": still}
        self.assertFalse(climb_signal(before, before, arena)[2])
        self.assertFalse(climb_signal(before, top, arena)[2])
        self.assertTrue(climb_signal(top, top, arena)[2])

    def test_climb_requires_stopping_on_the_platform(self):
        arena = climb_arena(2, random.Random(2))
        x, _, z = arena["items"][2]["position"]
        for velocity in ((0.0, 0.0, 9.0), (0.0, 2.0, 0.0), (0.0, -2.0, 0.0)):  # sliding, rising, falling
            state = {"position": (x, arena["height"] + 0.4, z), "velocity": velocity}
            self.assertEqual(climb_signal(state, state, arena), (0.0, False, False))

    def test_slalom_rewards_both_openings_and_symmetric_detours(self):
        for seed in range(20):
            arena = avoid_arena(3, random.Random(seed))
            def distance(x, z):
                return avoid_distance({"position": (x, 0, z)}, arena)
            gx, gz = arena["goal"]
            self.assertEqual(distance(gx, gz), 0)
            self.assertGreater(distance(20, 5), math.dist((20, 5), arena["goal"]))
            for zone in arena["items"][2:]:
                cx, _, cz = zone["position"]
                side = 1 if cx < 20 else -1
                x = cx + side * (zone["size"][0] / 2 + 0.5)
                self.assertLess(distance(x, cz - 3), distance(x - side, cz - 3))


class LearnerTests(unittest.TestCase):
    def test_greedy_table_is_read_only_and_load_replaces_old_states(self):
        table = QTable(2, lambda x: x)
        self.assertEqual(table.act(1, greedy=True), 0)
        self.assertFalse(table.q)
        table.observe(1, 0, 1.0, 2, True)
        table.load_state_dict({"q": {2: [0, 1]}})
        self.assertEqual(set(table.q), {2})
        self.assertEqual(table.act(2, greedy=True), 1)

    def test_dqn_waits_for_a_full_batch(self):
        agent = DQN(1, 2, warmup=1, batch=2)
        x = np.zeros(1, dtype=np.float32)
        agent.observe(x, 0, 1, x, True)
        self.assertFalse(agent.opt.state)
        agent.observe(x, 1, 1, x, True)
        self.assertTrue(agent.opt.state)

    def test_ppo_greedy_action_does_not_replace_training_action_and_tail_is_consumed(self):
        agent = PPO(1, 2, n_steps=10, epochs=2)
        x = np.zeros(1, dtype=np.float32)
        a = agent.act(x)
        last = agent._last
        agent.act(x + 1, greedy=True)
        self.assertEqual(last, agent._last)
        agent.observe(x, a, 1, x, True)
        agent.finish()
        agent.finish()
        self.assertEqual(agent.updates, 1)
        self.assertTrue(all(torch.isfinite(p).all() for p in agent.pi.parameters()))

    def test_wrong_checkpoint_task_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "policy.pt"
            path.with_name("results.json").write_text('{"task":"explore"}')
            with self.assertRaisesRegex(ValueError, "metadata"):
                load_policy("climb", path)
