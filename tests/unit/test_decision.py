import ast
import itertools
import json
import queue
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from decision import rules, train
from decision.corridor import SMALL, Corridor
from decision.env import ATOMS, DECISION_COST, GAMMA, MAX_DECISIONS, SKILLS, DecisionEnv, available, read_atoms
from decision.ndnf import NDNFPPO, NeuralDNFMT, delta_at, policy
from decision.tasks import FAMILIES, STEP_LIMIT, goal_reward, make_arena
from perception.types import Agent, Graph, Node, Relation
from skills.tasks import to_yaml

SHAPE = (256, 256, 3)


def node(name, label, box=(100, 100, 120, 130), visibility="visible", existence=0.9):
    return Node(name, {label: 0.9}, 0.1, {}, box, visibility, existence, 0.9, "tracker", 0, 0.0, 1)


def graph(*nodes, relations=(), t=0, vy=0.0):
    return Graph("e", t, t * 0.06, Agent(velocity=(0.0, vy, 0.0)), nodes, relations)


def true_atoms(*nodes, relations=(), **kwargs):
    atoms = read_atoms(graph(*nodes, relations=relations), SHAPE, kwargs.pop("on_platform", False), **kwargs)
    return {a for a, v in zip(ATOMS, atoms) if v > 0}


def every_input(n):
    return np.array(list(itertools.product((-1.0, 1.0), repeat=n)), np.float32)


class LogicLayerTests(unittest.TestCase):
    def test_saturated_weights_are_and_then_or(self):
        net = NeuralDNFMT(3, 2, 1, delta=1.0)
        with torch.no_grad():
            net.conj.copy_(torch.tensor([[6.0, -6, 0], [0, 0, 6]]))  # a and not b; c
            net.disj.copy_(torch.tensor([[6.0, 6]]))
        x = every_input(3)
        a, b, c = (x > 0).T
        np.testing.assert_array_equal((net(torch.as_tensor(x)) > 0).numpy()[:, 0], (a & ~b) | c)

    def test_policy_is_a_distribution_over_available_actions(self):
        p = policy(torch.tensor([[1.0, 5.0, 2.0]]), torch.tensor([[True, False, True]]))
        self.assertEqual(float(p[0, 1]), 0.0)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=6)

    def test_empty_mask_rejects_the_entire_batch(self):
        with self.assertRaisesRegex(ValueError, "available action"):
            policy(torch.zeros(2, 2), torch.tensor([[True, False], [False, False]]))

    def test_delta_follows_the_papers_schedule(self):
        self.assertEqual(delta_at(29), 0.1)
        self.assertAlmostEqual(delta_at(30), 0.11)
        self.assertAlmostEqual(delta_at(35), 0.121)
        self.assertEqual(delta_at(10_000), 1.0)


class LearnerTests(unittest.TestCase):
    def test_greedy_evaluation_preserves_pending_training_action(self):
        agent = NDNFPPO(1, 2, 2, updates=1)
        obs = np.ones(1, np.float32)
        mask = np.array([True, False])
        action = agent.act(obs, mask)
        value = float(agent.critic(torch.as_tensor(obs)).detach())
        mask[:] = [False, True]
        self.assertEqual(agent.act(-obs, mask, greedy=True), 1)
        agent.observe(obs, action, 1.0, True)
        transition = agent.rollout[0]
        np.testing.assert_array_equal(transition[1], [True, False])
        self.assertEqual(transition[6], value)

    def test_longer_skills_discount_the_future_more(self):
        agent = NDNFPPO(1, 2, 2, updates=1, gamma=0.9, lam=1.0, n_steps=100)
        x = np.ones(1, np.float32)
        for reward, done, duration in ((0.0, False, 5), (1.0, True, 1)):
            agent.act(x)
            agent.observe(x, 0, reward, done, duration)
        returns = [row[5] for row in agent.rollout]  # last decision first
        np.testing.assert_allclose(returns, [1.0, 0.9 ** 5], atol=1e-6)

    def test_learns_from_feedback_and_never_picks_a_masked_skill(self):
        torch.manual_seed(0), np.random.seed(0)
        agent = NDNFPPO(2, 3, 4, updates=25, n_steps=64, delta={"delay": 3, "every": 1, "rate": 1.2})
        mask, rng = np.array([True, True, False]), random.Random(0)
        while agent.updates < agent.total_updates:
            x = np.array([rng.choice((-1, 1)), rng.choice((-1, 1))], np.float32)
            a = agent.act(x, mask)
            self.assertNotEqual(a, 2)
            agent.observe(x, a, float(a == (x[0] > 0)), True)
        x = every_input(2)
        masks = np.tile(mask, (4, 1))
        self.assertEqual([agent.act(row, mask, greedy=True) for row in x], [int(row[0] > 0) for row in x])
        found, _ = rules.deterministic(agent.net, x, masks)
        self.assertEqual(found.fidelity, 1.0)
        np.testing.assert_array_equal(found.fires(x, masks).argmax(1), x[:, 0] > 0)


class RuleTests(unittest.TestCase):
    def test_rules_say_exactly_what_the_thresholded_network_computes(self):
        x, mask = every_input(5), np.ones((32, 3), bool)
        for seed in range(15):
            torch.manual_seed(seed)
            net = NeuralDNFMT(5, 6, 3, delta=1.0)
            with torch.no_grad():
                net.conj.mul_(20), net.disj.mul_(20)
            found, hard = rules.deterministic(net, x, mask)
            np.testing.assert_array_equal(found.fires(x, mask), (hard(torch.as_tensor(x)) > 0).numpy())
            target = policy(net(torch.as_tensor(x)), torch.as_tensor(mask)).argmax(1).numpy()
            fires = found.fires(x, mask)
            agree = (fires.sum(1) == 1) & fires[range(32), target]
            self.assertAlmostEqual(found.fidelity, agree.mean(), places=6)

    def test_empty_conjunction_is_false_and_text_reads_as_rules(self):
        found = rules.Rules({0: [(0, True), (1, False)], 1: [], 2: [(1, True)]},
                            {0: [(0, True)], 1: [(0, False), (1, True), (2, False)]}, 2)
        x = every_input(2)
        a, b = (x > 0).T
        np.testing.assert_array_equal(found.fires(x, np.ones((4, 2), bool)).T, [a & ~b, ~(a & ~b) | ~b])
        self.assertEqual(found.text(["ramp", "goal"], ["climb", "rotate"]).splitlines(),
                         ["conj_0 :- ramp, not goal.", "action(climb) :- conj_0.", "action(rotate) :- not conj_0.",
                          "action(rotate) :- not goal."])

    def test_export_carries_preconditions_even_for_unconditional_clauses(self):
        found = rules.Rules({0: []}, {0: [(0, False)]}, 2, masked=True)
        self.assertEqual(found.text(["goal"], ["rotate", "interact"]), "action(rotate) :- available(rotate).")
        net = NeuralDNFMT(1, 1, 2, delta=1.0)
        with torch.no_grad():
            net.conj.fill_(6)
            net.disj.copy_(torch.tensor([[-6.0], [6.0]]))
        mask = np.array([[True, False], [True, True]])
        found, _ = rules.deterministic(net, every_input(1), mask)
        self.assertEqual(found.fidelity, 1.0)
        text = found.text(["goal"], ["rotate", "interact"])
        self.assertIn("action(interact) :- goal, available(interact).", text)

    def test_printed_thirds_sum_to_exactly_one(self):
        net = NeuralDNFMT(1, 1, 3, delta=1.0)
        with torch.no_grad():
            net.disj.zero_()
        text, _, _ = rules.stochastic(net, every_input(1))
        self.assertEqual(sum(int(part.split("::")[0].split(".")[1]) for part in text.split("; ")), 1_000_000)

    def test_stochastic_probabilities_sum_to_one(self):
        corridor = Corridor(SMALL, walls_only=True)
        torch.manual_seed(0)
        net = NeuralDNFMT(2, 4, 2, delta=1.0)
        with torch.no_grad():
            net.conj.mul_(20), net.disj.mul_(5)
        text, _, shift = rules.stochastic(net, corridor.situations(), atoms=corridor.atoms, actions=("left", "right"))
        heads = [line.split(" :- ")[0] for line in text.splitlines() if "::" in line]
        self.assertTrue(heads)
        for head in heads:
            self.assertAlmostEqual(sum(float(part.split("::")[0]) for part in head.split("; ")), 1.0, places=2)
        self.assertGreaterEqual(shift, 0)


class AtomTests(unittest.TestCase):
    def test_beliefs_not_facts(self):
        self.assertEqual(true_atoms(), set())
        self.assertEqual(true_atoms(node("g", "GoodGoal"), node("z", "DeathZone", existence=0.3)), {"goal"})
        self.assertEqual(true_atoms(node("g", "GoodGoalMulti", visibility="occluded")), {"remembered_goal"})
        self.assertEqual(true_atoms(node("z", "DeathZone", visibility="lost")), {"remembered_danger"})
        self.assertEqual(true_atoms(node("z", "DeathZone", visibility="terminated", existence=0.0)), set())

    def test_platform_underfoot_is_not_a_wall_ahead(self):
        self.assertEqual(true_atoms(node("p", "Wall", (0, 131, 256, 256)), on_platform=True), {"on_platform"})
        self.assertEqual(true_atoms(node("w", "Wall", (0, 60, 256, 256))), {"wall"})

    def test_relations_and_the_previous_skill(self):
        hazard = Relation("g", "danger_between", "z", None, 0.4, "task_rule", 0, 0.0)
        atoms = true_atoms(node("g", "GoodGoal"), node("z", "DeathZone"), relations=(hazard,), last="rotate",
                           timed_out=True)
        self.assertEqual(atoms, {"goal", "danger", "danger_ahead", "after_rotate", "timed_out"})

    def test_preconditions(self):
        def skills(*nodes, **kwargs):
            atoms = read_atoms(graph(*nodes), SHAPE, kwargs.get("on_platform", False))
            return {s for s, ok in zip(SKILLS, available(atoms)) if ok}
        self.assertEqual(skills(), {"rotate", "observe"})
        self.assertEqual(skills(node("r", "Ramp"), node("g", "GoodGoal")), {"rotate", "observe", "climb", "interact"})
        self.assertEqual(skills(node("z", "HotZone", visibility="lost")), {"rotate", "observe", "avoid"})
        self.assertEqual(skills(on_platform=True), {"rotate", "observe", "balance", "drop"})


class OptionTests(unittest.TestCase):
    def env(self, rewards, total=2.0, terminal=False, danger=lambda t: ()):
        goal, frames = node("g", "GoodGoal", (190, 100, 210, 130)), iter(rewards)
        env = DecisionEnv.__new__(DecisionEnv)
        env.arena, env.height, env.started_high, env.decisions, env.collected = {"total": total}, 0.0, False, 0, 0.0
        env.t, env.gained, env.done, env.start = 0, 0.0, False, (0, 0, 0)
        env.policies = {s: type("Fixed", (), {"act": lambda self, obs, greedy: 0})() for s in SKILLS}
        clock = itertools.count(1)

        def frame(t, reward=0.0, last=False):
            return {"graph": graph(goal, *danger(t), t=t), "image": np.zeros(SHAPE, np.uint8), "env_reward": reward,
                    "terminal": last and terminal, "velocity": (0.0, 0.0, 0.0)}
        env.state = frame(0)
        env._act = lambda move: None
        left = [len(rewards)]

        def perceive(move):
            left[0] -= 1
            return frame(next(clock), next(frames), left[0] == 0)
        env._perceive = perceive
        return env

    def test_budget_spans_skills_and_stops_before_an_extra_action(self):
        env = self.env([-0.01] * (STEP_LIMIT + 50))
        policy = env.policies["interact"] = Mock()
        policy.act.return_value = 0
        _, _, _, over, _ = env.run(SKILLS.index("rotate"))
        self.assertFalse(over)
        for _ in range(5):
            *_, over, _ = env.run(SKILLS.index("interact"))
            self.assertFalse(over)
        *_, over, info = env.run(SKILLS.index("interact"))
        self.assertTrue(over)
        self.assertEqual((env.t, info["duration"], info["reason"]), (STEP_LIMIT, 50, "step_limit"))
        self.assertEqual(policy.act.call_count, STEP_LIMIT - 50)
        with self.assertRaises(RuntimeError):
            env.run(SKILLS.index("rotate"))

    def test_decision_limit_still_stops_short_calls(self):
        env = self.env([-0.01] * STEP_LIMIT)
        for i in range(MAX_DECISIONS):
            *_, done, info = env.run(SKILLS.index("observe"))
            self.assertEqual(done, i == MAX_DECISIONS - 1)
            self.assertTrue(info["achieved"])
        self.assertLess(env.t, STEP_LIMIT)

    def test_last_step_reward_and_terminal_take_precedence(self):
        for terminal, reason in [(True, "terminal"), (False, "reward")]:
            env = self.env([2.0], terminal=terminal)
            env.t = STEP_LIMIT - 1
            _, _, feedback, over, info = env.run(SKILLS.index("interact"))
            self.assertEqual((env.t, over, info["reason"], info["solved"]), (STEP_LIMIT, True, reason, True))
            self.assertAlmostEqual(feedback, 1 - DECISION_COST)

    def test_a_second_hazard_interrupts_even_with_one_in_memory(self):
        def hazards(t):
            known = node("old", "DeathZone", visibility="lost")
            new = node("new", "HotZone", existence=0.9 if t >= 3 else 0.4)
            return known, new
        env = self.env([-0.01] * 105, danger=hazards)
        policy = env.policies["interact"] = Mock()
        policy.act.return_value = 0
        *_, over, info = env.run(SKILLS.index("interact"))
        self.assertEqual((over, info["reason"], info["duration"]), (False, "danger", 3))
        self.assertEqual(policy.act.call_count, 3)
        *_, info = env.run(SKILLS.index("interact"))
        self.assertEqual(info["reason"], "horizon")

    def test_death_overrides_prior_pickups_in_the_same_call(self):
        env = self.env([1.9, -1.0], terminal=True)
        *_, over, info = env.run(SKILLS.index("collect"))
        self.assertEqual((over, info["solved"], info["achieved"]), (True, False, False))

    def test_goal_feedback_is_discounted_and_scaled(self):
        env = self.env([-0.01, -0.01, 1.9], terminal=True)
        _, _, feedback, over, info = env.run(SKILLS.index("interact"))
        self.assertAlmostEqual(feedback, GAMMA ** 2 * 1.9 / 2 - DECISION_COST)
        self.assertEqual((over, info["solved"], info["duration"], info["reason"]), (True, True, 3, "terminal"))

    def test_death_is_negative_and_ends_the_episode(self):
        _, _, feedback, over, info = self.env([-0.01, -1.01], terminal=True).run(SKILLS.index("interact"))
        self.assertAlmostEqual(feedback, -GAMMA - DECISION_COST)
        self.assertEqual((over, info["solved"], info["achieved"]), (True, False, False))

    def test_timeout_is_reported_to_the_next_decision(self):
        atoms, _, feedback, over, info = self.env([-0.01] * 60).run(SKILLS.index("rotate"))
        self.assertEqual((over, info["reason"], info["duration"]), (False, "horizon", 50))
        self.assertAlmostEqual(feedback, -DECISION_COST)
        self.assertTrue({"after_rotate", "timed_out"} <= {a for a, v in zip(ATOMS, atoms) if v > 0})

    def test_a_hazard_noticed_on_the_way_hands_control_back(self):
        def zone(since, **kwargs):
            return lambda t: (node("z", "DeathZone", **kwargs),) if t >= since else ()
        atoms, mask, feedback, over, info = self.env([-0.01] * 60, danger=zone(3)).run(SKILLS.index("interact"))
        self.assertEqual((over, info["reason"], info["duration"], info["achieved"]), (False, "danger", 3, False))
        self.assertAlmostEqual(feedback, -DECISION_COST)
        self.assertEqual({a for a, v in zip(ATOMS, atoms) if v > 0}, {"goal", "danger", "after_interact"})
        self.assertTrue(mask[SKILLS.index("avoid")])
        # Not for a hazard the policy already knew about, a doubtful one, or a skill that handles hazards.
        for skill, danger in (("interact", zone(0)), ("interact", zone(3, existence=0.4)), ("avoid", zone(3)),
                              ("interact", lambda t: (node("z", "DeathZone", visibility="visible" if t > 3 else "lost"),))):
            *_, info = self.env([-0.01] * 200, danger=danger).run(SKILLS.index(skill))
            self.assertEqual(info["reason"], "horizon")


class ArenaTests(unittest.TestCase):
    def test_reward_uses_the_size_sent_to_unity(self):
        arena = {"items": [{"name": "GoodGoal", "size": (1.234, 1.234, 1.234)}]}
        self.assertEqual(goal_reward(arena), 1.23)

    def test_families_are_valid_and_held_out(self):
        for family, (_, plan) in FAMILIES.items():
            self.assertTrue(set(plan) <= set(SKILLS))
            texts = set()
            for split, i in itertools.product(("train", "test"), range(10)):
                arena = make_arena(family, random.Random(f"decision/{split}/{family}/{i}"))
                self.assertEqual(arena["items"][0]["name"], "Agent")
                self.assertGreater(arena["total"], 0)
                for item in arena["items"]:
                    x, y, z = item["position"]
                    self.assertTrue(0 < x < 40 and 0 <= y < 10 and 0 < z < 40, (family, item))
                texts.add(to_yaml(arena["items"], 100))
            self.assertEqual(len(texts), 20, family)

    def test_no_privileged_code_is_loaded(self):
        code = ("import sys; import decision.env, decision.tasks, decision.rules; assert not any(k.startswith("
                "('perception.privileged_capture', 'perception.dataset', 'perception.curriculum')) for k in sys.modules)")
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_notebooks_parse(self):
        paths = sorted((Path(__file__).resolve().parents[2] / "notebooks/decision").glob("*.ipynb"))
        self.assertTrue(paths)
        for path in paths:
            for cell in json.loads(path.read_text())["cells"]:
                if cell["cell_type"] == "code":
                    ast.parse("".join(cell["source"]), filename=str(path))


class TrainTests(unittest.TestCase):
    def work(self, jobs, env):
        tasks, results = queue.Queue(), queue.Queue()
        for job in [*jobs, None]:
            tasks.put(job)
        with patch("decision.train.DecisionEnv", side_effect=env):
            train._work(0, {}, tasks, results)
        return [results.get() for _ in jobs]

    def test_abandoned_batch_cannot_supply_the_next_batch(self):
        results = queue.Queue()
        tasks = Mock()
        tasks.put.side_effect = lambda job: results.put((job[0], job[1], [], None))
        with patch.object(train.multiprocessing, "get_context") as context:
            context.return_value.Queue.side_effect = [tasks, results]
            sims = train.Simulators(n=2)
        # Force the old allocator to reuse a dictionary address.
        with patch.object(train, "id", return_value=1, create=True):
            batch = sims.play(["first", "stale"])
            self.assertEqual(next(batch)[:2], ("first", "first"))
            batch.close()
            self.assertEqual(list(sims.play(["a", "b"])), [("a", "a", []), ("b", "b", [])])

    def test_worker_learns_plays_greedily_and_survives_a_crash(self):
        atoms, mask = -np.ones(len(ATOMS), np.float32), np.array([s in ("rotate", "observe") for s in SKILLS])
        arena = {"family": "behind"}
        good, broken = Mock(), Mock()
        good.reset.return_value = atoms, mask
        info = {"solved": True, "collected": 1.0, "duration": 7}
        good.run.side_effect = lambda skill: (atoms, mask, 0.5, True, info)
        broken.reset.side_effect = RuntimeError("simulator died")
        weights = NDNFPPO(len(ATOMS), len(SKILLS), 4, 1).state_dict()
        out = self.work([(0, arena, weights, False), (1, arena, weights, False), (2, arena, weights, True),
                         (3, arena, None, False)], [broken, good])
        self.assertIn("simulator died", out[0][3])
        broken.close.assert_called_once()
        self.assertEqual([len(o[2]) for o in out], [0, 1, 0, 0])  # only the learning episode returns transitions
        self.assertTrue(all(o[1]["solved"] and o[3] is None for o in out[1:]))
        self.assertTrue(all(mask[c.args[0]] for c in good.run.call_args_list))
        good.close.assert_called_once()

    def test_learner_updates_on_transitions_from_other_processes(self):
        worker, learner = (NDNFPPO(3, 2, 4, 5, n_steps=n, batches=2) for n in (10**6, 6))
        worker.load_state_dict(learner.state_dict())
        for i in range(6):
            obs = np.ones(3, np.float32)
            worker.observe(obs, worker.act(obs, np.array([True, True])), 1.0 * (i % 2), True)
        before = learner.net.conj.detach().clone()
        self.assertFalse(learner.add(worker.rollout[:3]))
        self.assertTrue(learner.add(worker.rollout[3:]))
        self.assertEqual((learner.updates, learner.rollout), (1, []))
        self.assertFalse(torch.equal(before, learner.net.conj))

    def test_training_writes_running_totals(self):
        worker, mask = NDNFPPO(len(ATOMS), len(SKILLS), 4, 2, n_steps=10**6), np.array([s == "rotate" or s == "observe" for s in SKILLS])

        def episodes(arenas, agent):
            for arena in arenas:
                worker.rollout, trace = [], []
                for i in range(2):
                    obs = -np.ones(len(ATOMS), np.float32)
                    worker.observe(obs, worker.act(obs, mask), 0.5, i == 1)
                    trace.append({"atoms": obs, "mask": mask})
                yield arena, {"family": arena["family"], "solved": True, "return": 1.0, "trace": trace, "steps": 7}, worker.rollout
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "run"
            train.train(Mock(play=episodes), [{"family": f} for f in "ab"], run, updates=2, n_conj=4, n_steps=8, batches=2,
                        report=lambda _: None)
            lines = [json.loads(line) for line in (run / "progress.jsonl").read_text().splitlines()]
            self.assertEqual([(q["decisions"], q["steps"], q["episodes"]) for q in lines], [(8, 28, 4), (16, 56, 4)])
            self.assertEqual(sum(n for *_, n in json.loads((run / "situations.json").read_text())), 16)
            with self.assertRaises(FileExistsError):  # never writes over an earlier run
                train.train(Mock(play=episodes), [], run)

    def test_summary_is_per_family(self):
        rows = [{"family": f, "solved": s, "return": 1.0, "trace": [0, 0]} for f, s in (("a", True), ("a", False), ("b", True))]
        found = train.summary(rows)
        self.assertEqual((found["families"], found["decisions"]), ({"a": 0.5, "b": 1.0}, 2.0))
        self.assertAlmostEqual(found["solved"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
