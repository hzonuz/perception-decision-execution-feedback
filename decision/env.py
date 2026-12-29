from dataclasses import replace

import numpy as np

from decision.tasks import STEP_LIMIT
from perception.sources import FIXED_TIMESTEP_SECONDS
from perception.types import VISIBLE
from skills.env import DECISION_PERIOD, SkillEnv
from skills.execution import GROUPS, REMEMBERED, SkillExecution, can_locate, load_policy
from skills.tasks import TASKS

SKILLS = tuple(TASKS)
SEEN = ("goal", "yellow_goal", "ramp", "wall", "danger", "remembered_goal", "remembered_danger",
        "goal_on_platform", "danger_ahead", "goal_blocked", "more_goals_left", "more_goals_right", "on_platform")
ATOMS = (*SEEN, *(f"after_{s}" for s in SKILLS), "timed_out")
REWARDS = GROUPS["goal"] | GROUPS["multi"]

# Any listed belief enables the skill. Rotate and observe are always available.
NEEDS = {
    "climb": ("ramp",),
    "collect": ("yellow_goal",),
    "interact": ("goal",),
    "explore": ("wall",),
    "balance": ("on_platform",),
    "avoid": ("danger", "remembered_danger"),
    "drop": ("on_platform",),
}
INTERRUPTIBLE = ("interact", "collect", "explore")

GAMMA = 0.997
DECISION_COST = 0.02
MAX_DECISIONS = 12
ACHIEVED = ("centred", "goal_visible", "plateau", "dropping", "reward")


def label(node):
    return max(node.scores, key=node.scores.get, default=None)


def underfoot(node, height, width):
    x0, y0, x1, y1 = node.box
    return label(node) in GROUPS["wall"] and y1 >= 0.97 * height and y0 >= 0.45 * height and x1 - x0 >= 0.6 * width


def read_atoms(graph, shape, on_platform, last=None, timed_out=False):
    nodes = [n for n in graph.nodes if n.existence >= 0.5]
    kinds = {label(n) for n in nodes if n.visibility in VISIBLE and not underfoot(n, *shape[:2])}
    rewards = {n.id for n in nodes if label(n) in REWARDS}

    subjects = rewards | {"agent"}
    relations = {}
    for edge in graph.relations:
        if edge.subject in subjects:
            relations[edge.predicate] = max(relations.get(edge.predicate, 0), edge.probability)

    # Geometric relations already include the confidence of both objects.
    visible_danger = bool(kinds & GROUPS["danger"])
    true = {
        "goal": bool(kinds & GROUPS["goal"]),
        "yellow_goal": bool(kinds & GROUPS["multi"]),
        "ramp": bool(kinds & GROUPS["ramp"]),
        "wall": bool(kinds & GROUPS["wall"]),
        "danger": visible_danger,
        "remembered_goal": not kinds & REWARDS and any(n.id in rewards and n.visibility in REMEMBERED for n in nodes),
        "remembered_danger": not visible_danger and bool(hazard_ids(graph)),
        "goal_on_platform": relations.get("on", 0) >= 0.25,
        "danger_ahead": relations.get("danger_between", 0) >= 0.25,
        "goal_blocked": relations.get("path_blocked_by", 0) >= 0.25,
        "more_goals_left": relations.get("more_goals_left", 0) >= 0.5,
        "more_goals_right": relations.get("more_goals_right", 0) >= 0.5,
        "on_platform": on_platform,
        "timed_out": timed_out,
    }
    if last is not None:
        true[f"after_{last}"] = True
    return np.array([1.0 if true.get(a) else -1.0 for a in ATOMS], np.float32)


def available(atoms):
    true = dict(zip(ATOMS, np.asarray(atoms) > 0))
    return np.array([s not in NEEDS or any(true[a] for a in NEEDS[s]) for s in SKILLS])


def hazard_ids(graph):
    return {n.id for n in graph.nodes if n.existence >= 0.5 and label(n) in GROUPS["danger"]
            and can_locate(n, "danger")}


def goals_only(graph):
    return replace(graph, nodes=tuple(n for n in graph.nodes if label(n) in REWARDS), relations=())


class DecisionEnv(SkillEnv):
    def __init__(self, **launch):
        self.policies = {name: load_policy(name) for name in SKILLS}
        self.height = 0.0
        super().__init__(TASKS["rotate"], **launch)

    def reset(self, arena):
        self.height = 0.0
        super().reset(arena)
        shape = self.state["image"].shape[:2]
        self.started_high = any(n.visibility in VISIBLE and underfoot(n, *shape) for n in self.state["graph"].nodes)
        self.decisions, self.collected = 0, 0.0
        return self._read()

    def _perceive(self, move):
        state = super()._perceive(move)
        self.height += state["velocity"][1] * FIXED_TIMESTEP_SECONDS * DECISION_PERIOD
        return state

    def _read(self, last=None, timed_out=False):
        falling = self.state["velocity"][1] < -0.5
        on_platform = not falling and (self.height > 0.7 or (self.started_high and self.height > -0.5))
        atoms = read_atoms(self.state["graph"], self.state["image"].shape, on_platform, last, timed_out)
        return atoms, available(atoms)

    def _feedback(self, reward):
        if reward > 0.1:
            self.collected += reward
            return reward / self.arena["total"]
        if reward < -0.5:
            return -1.0
        return 0.0

    def _interrupt(self, known_hazards):
        if self.t >= STEP_LIMIT:
            return "step_limit"
        if known_hazards is not None and hazard_ids(self.state["graph"]) - known_hazards:
            return "danger"
        return None

    def run(self, skill, record=None):
        if self.done:
            raise RuntimeError("reset the decision environment before running another skill")
        name = SKILLS[skill]
        call = SkillExecution(name, self.policies[name])
        known = hazard_ids(self.state["graph"]) if name in INTERRUPTIBLE else None
        feedback = -DECISION_COST
        reward = 0.0
        while True:
            graph = self.state["graph"]
            move = call.step(
                goals_only(graph) if name == "rotate" else graph,
                self.state["image"],
                reward=reward,
                terminal=self.state["terminal"],
                interrupt=self._interrupt(known),
            )
            if move is None:
                return self._finish(call, feedback)

            self._advance(move)
            reward = self.state["env_reward"]
            feedback += GAMMA ** (call.steps - 1) * self._feedback(reward)
            if record is not None:
                record.append(self.state)

    def _finish(self, call, feedback):
        self.decisions += 1
        name = call.task["name"]
        died = self.state["terminal"] and self.state["env_reward"] < -0.5
        solved = not died and self.collected >= 0.9 * self.arena["total"]
        waited = name == "observe" and call.reason == "horizon"
        achieved = not died and (waited or call.reason in ACHIEVED or call.gained > 0.1)
        timed_out = call.reason == "horizon" and not achieved
        self.done = bool(self.state["terminal"] or solved or self.t >= STEP_LIMIT or self.decisions >= MAX_DECISIONS)
        info = {"skill": name, "duration": call.steps, "reason": call.reason, "achieved": achieved,
                "solved": solved, "collected": self.collected / self.arena["total"]}
        return *self._read(name, timed_out), feedback, self.done, info


def play(env, arena, choose, learn=None):
    atoms, mask = env.reset(arena)
    total, trace, over = 0.0, [], False
    while not over:
        skill = choose(atoms, mask)
        next_atoms, next_mask, feedback, over, info = env.run(skill)
        if learn:
            learn(atoms, skill, feedback, over, info["duration"])
        trace.append({**info, "atoms": atoms, "mask": mask, "feedback": feedback})
        atoms, mask, total = next_atoms, next_mask, total + feedback
    return {"solved": info["solved"], "collected": info["collected"], "return": total, "trace": trace,
            "steps": sum(s["duration"] for s in trace), "family": arena["family"]}
