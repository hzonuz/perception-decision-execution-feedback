from dataclasses import replace

import numpy as np

from decision.tasks import STEP_LIMIT
from perception.sources import FIXED_TIMESTEP_SECONDS
from perception.types import VISIBLE
from skills.env import DECISION_PERIOD, SkillEnv
from skills.execution import GROUPS, REMEMBERED, SkillExecution, can_locate, label, load_policy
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


def underfoot(node, height, width):
    x0, y0, x1, y1 = node.box
    return label(node) in GROUPS["wall"] and y1 >= 0.97 * height and y0 >= 0.45 * height and x1 - x0 >= 0.6 * width


def read_atoms(graph, shape, on_platform, last=None, timed_out=False):
    visible = set()
    goal_ids = set()
    remembers_goal = False
    for node in graph.nodes:
        if node.existence < 0.5:
            continue
        kind = label(node)
        if kind in REWARDS:
            goal_ids.add(node.id)
            if node.visibility in REMEMBERED:
                remembers_goal = True
        if node.visibility in VISIBLE and not underfoot(node, *shape[:2]):
            visible.add(kind)

    relations = {}
    for edge in graph.relations:
        if edge.subject == "agent" or edge.subject in goal_ids:
            previous = relations.get(edge.predicate, 0)
            relations[edge.predicate] = max(previous, edge.probability)

    sees_danger = bool(visible & GROUPS["danger"])
    beliefs = {
        "goal": bool(visible & GROUPS["goal"]),
        "yellow_goal": bool(visible & GROUPS["multi"]),
        "ramp": bool(visible & GROUPS["ramp"]),
        "wall": bool(visible & GROUPS["wall"]),
        "danger": sees_danger,
        "remembered_goal": remembers_goal and visible.isdisjoint(REWARDS),
        "remembered_danger": not sees_danger and bool(hazard_ids(graph)),
        "goal_on_platform": relations.get("on", 0) >= 0.25,
        "danger_ahead": relations.get("danger_between", 0) >= 0.25,
        "goal_blocked": relations.get("path_blocked_by", 0) >= 0.25,
        "more_goals_left": relations.get("more_goals_left", 0) >= 0.5,
        "more_goals_right": relations.get("more_goals_right", 0) >= 0.5,
        "on_platform": on_platform,
        "timed_out": timed_out,
    }
    if last is not None:
        beliefs[f"after_{last}"] = True
    return np.array([1.0 if beliefs.get(atom) else -1.0 for atom in ATOMS], np.float32)


def available(atoms):
    beliefs = dict(zip(ATOMS, np.asarray(atoms) > 0))
    return np.array([
        skill not in NEEDS or any(beliefs[atom] for atom in NEEDS[skill])
        for skill in SKILLS
    ])


def hazard_ids(graph):
    return {
        node.id for node in graph.nodes
        if node.existence >= 0.5 and label(node) in GROUPS["danger"] and can_locate(node, "danger")
    }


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
        known_hazards = hazard_ids(self.state["graph"]) if name in INTERRUPTIBLE else None
        feedback = -DECISION_COST
        reward = 0.0
        while True:
            graph = self.state["graph"]
            move = call.step(
                goals_only(graph) if name == "rotate" else graph,
                self.state["image"],
                reward=reward,
                terminal=self.state["terminal"],
                interrupt=self._interrupt(known_hazards),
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
    trace = []
    total = 0.0
    steps = 0
    while True:
        skill = choose(atoms, mask)
        next_atoms, next_mask, feedback, done, info = env.run(skill)
        if learn:
            learn(atoms, skill, feedback, done, info["duration"])
        trace.append({**info, "atoms": atoms, "mask": mask, "feedback": feedback})
        total += feedback
        steps += info["duration"]
        if done:
            break
        atoms, mask = next_atoms, next_mask
    return {
        "solved": info["solved"],
        "collected": info["collected"],
        "return": total,
        "trace": trace,
        "steps": steps,
        "family": arena["family"],
    }
