from pathlib import Path

import numpy as np

from perception.types import VISIBLE
from skills.tasks import AT_REST, LEVEL, TASKS, centred

# Translation and rotation use separate action branches.
ACTIONS = {
    "stay": (0, 0), "forward": (1, 0), "back": (2, 0), "right": (0, 1), "left": (0, 2),
    "forward_right": (1, 1), "forward_left": (1, 2),
}

GROUPS = {
    "goal": {"GoodGoal"},
    "multi": {"GoodGoalMulti"},
    "danger": {"BadGoal", "BadGoalMulti", "DeathZone", "HotZone"},
    "wall": {"Wall", "WallTransparent"},
    "ramp": {"Ramp"},
    "any": None,  # whatever is most prominent
}
SLOT_FIELDS = ("seen", "x", "bottom", "width", "height")
SLOT_SIZE = len(SLOT_FIELDS)
MIN_RISE = 0.5  # units; ramps are 2 to 3 high
REMEMBERED = ("occluded", "out_of_view", "unobservable")
MIRRORED = {"left": "right", "right": "left", "forward_left": "forward_right", "forward_right": "forward_left"}


def label(node):
    return max(node.scores, key=node.scores.get, default=None)


def can_locate(node, group):
    if node.visibility == "lost":
        return group == "danger" and node.existence >= 0.5
    return node.visibility in (*VISIBLE, *REMEMBERED)


def _slot_node(nodes, group, used, target_id):
    labels = GROUPS[group]
    candidates = []
    for node in nodes:
        if node.id in used or not can_locate(node, group):
            continue
        if target_id is not None and node.id != target_id:
            continue
        if labels is not None and label(node) not in labels:
            continue
        candidates.append(node)
    # A visible object outranks a remembered one, even if the latter looks closer.
    return max(candidates, key=lambda n: (n.visibility in VISIBLE, n.box[3]), default=None)


def observation(graph, image, slots, relations, turn, *, target_id=None):
    height, width = image.shape[:2]
    features = []
    used_ids = set()
    for index, group in enumerate(slots):
        pinned_id = target_id if index == 0 else None
        node = _slot_node(graph.nodes, group, used_ids, pinned_id)
        if node is None:
            features.extend([0.0] * SLOT_SIZE)
            continue
        used_ids.add(node.id)
        left, top, right, bottom = node.box
        features.extend([
            1.0 if node.visibility in VISIBLE else 0.5,
            (left + right) / width - 1.0,
            bottom / height,
            (right - left) / width,
            (bottom - top) / height,
        ])

    for predicate in relations:
        scores = (edge.probability for edge in graph.relations if edge.predicate == predicate)
        features.append(max(scores, default=0.0))
    if graph.agent is None or graph.agent.velocity is None:
        raise ValueError("skill policies require measured agent velocity")
    vx, vy, vz = graph.agent.velocity
    features.extend((vx / 10, vy / 10, vz / 10))
    if turn is not None:
        features.append(turn / 15)
    return np.array(features, dtype=np.float32)


def observation_names(task):
    names = []
    for index, group in enumerate(task["slots"]):
        names.extend(f"{group}{index}.{field}" for field in SLOT_FIELDS)
    names.extend(task["relations"])
    names.extend(("vx", "vy", "vz"))
    if task["turn"]:
        names.append("turn")
    return names


class SkillControl:
    def __init__(self, task):
        self.task = task
        self.tail = 3 + task["turn"]
        self.obs_dim = len(observation_names(task))
        self.n_actions = len(task["actions"])
        self._reset_control()

    def _reset_control(self):
        self.turn = 0
        self.flip = 0
        self.latched = None

    def _encode(self, graph, image, target_id=None):
        task = self.task
        obs = observation(graph, image, task["slots"], task["relations"],
                          self.turn if task["turn"] else None, target_id=target_id)
        self._canonical(obs)
        if task["latch"]:
            relations = obs[SLOT_SIZE * len(task["slots"]):-self.tail]
            if self.latched is None:
                self.latched = relations.copy()
            else:
                relations[:] = self.latched
        return obs

    def _move(self, action):
        if not 0 <= action < self.n_actions:
            raise ValueError(f"invalid action index {action}")
        name = self.task["actions"][action]
        if self.flip == -1:
            name = MIRRORED.get(name, name)
        move = ACTIONS[name]
        self.turn += {1: 1, 2: -1}.get(move[1], 0)
        return move

    def _canonical(self, obs):
        mirror_slot = self.task["mirror"]
        if mirror_slot is None:
            return obs
        offset = SLOT_SIZE * mirror_slot
        if self.flip == 0 and obs[offset] == 1:
            self.flip = -1 if obs[offset + 1] < 0 else 1
        if self.flip == -1:
            slot_end = SLOT_SIZE * len(self.task["slots"])
            obs[1:slot_end:SLOT_SIZE] *= -1  # every slot's x
            obs[-self.tail] *= -1  # sideways velocity
            if self.task["turn"]:
                obs[-1] *= -1
        return obs


def pickup_classes(reward):
    return frozenset(GROUPS["goal"] | GROUPS["multi"]) if reward > 0.1 else frozenset()


def load_policy(name, path=None):
    import json
    import torch
    from skills.algos import DQN, PPO, QTable

    task = TASKS[name]
    if path is None:
        folder = Path(__file__).resolve().parents[1] / "runs" / "skills" / name
        path = max(folder.glob("*/policy.pt"), default=None)
        if path is None:
            raise FileNotFoundError(f"No policy.pt found under {folder}")
    path = Path(path)
    features = observation_names(task)
    report = path.with_name("results.json")
    if report.exists():
        meta = json.loads(report.read_text())
        expected = {"task": name, "algorithm": task["algo"], "actions": list(task["actions"]),
                    "observation": features}
        if any(meta.get(key, value) != value for key, value in expected.items()):
            raise ValueError(f"Checkpoint metadata does not match {name}: {report}")
    n_actions = len(task["actions"])
    if task["algo"] == "q":
        policy = QTable(n_actions, task["key"])
    else:
        learner = {"dqn": DQN, "ppo": PPO}[task["algo"]]
        with torch.random.fork_rng(devices=[]):
            policy = learner(len(features), n_actions)
    policy.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return policy


class SkillExecution(SkillControl):
    def __init__(self, name, policy, *, target_id=None, side=None):
        super().__init__(TASKS[name])
        if target_id is not None and name not in ("interact", "explore"):
            raise ValueError("target_id selects an interact goal or an explore wall")
        if side is not None:
            if name != "drop" or side not in ("left", "right"):
                raise ValueError("side selects left or right for drop")
            self.latched = (1.0, 0.0) if side == "left" else (0.0, 1.0)
        self.policy, self.target_id = policy, target_id
        self.steps, self.reward, self.gained = 0, 0.0, 0.0
        self.reason = self._stamp = self._previous = None
        self._rise = 0.0  # height gained since the call began, from the agent's own vertical speed
        self._falling = self._level = 0

    def _validate_frame(self, graph, reward):
        if self.reason is not None:
            raise RuntimeError("skill already finished")
        if not np.isfinite(reward):
            raise ValueError("expected finite reward")
        if self._stamp is None:
            if reward:
                raise ValueError("pass reward only after the first action")
            return
        episode, index, time = self._stamp
        if graph.episode != episode or graph.index <= index or graph.time <= time:
            raise ValueError("expected a newer graph from the same episode")

    def step(self, graph, image, *, reward=0.0, terminal=False, interrupt=None):
        self._validate_frame(graph, reward)
        if terminal:
            self.reason = "terminal"
        else:
            obs = self._encode(graph, image, self.target_id)
            if self._stamp is not None:
                self._rise += graph.agent.velocity[1] * (graph.time - self._stamp[2])
            limit = "horizon" if self.steps >= self.task["horizon"] else interrupt
            self.reason = self._stop(obs, graph.agent.velocity, reward) or limit
        self.reward += reward
        self.gained += max(0.0, reward)
        if self.reason is not None:
            return None
        move = self._move(self.policy.act(obs, greedy=True))
        self.steps += 1
        self._stamp = graph.episode, graph.index, graph.time
        self._previous = obs
        return move

    def _stop(self, obs, velocity, reward):
        name = self.task["name"]
        if name == "rotate" and self.steps and centred(obs):
            return "centred"
        if name == "explore" and self._previous is not None and self._previous[SLOT_SIZE] == obs[SLOT_SIZE] == 1:
            return "goal_visible"
        if name in ("interact", "balance", "avoid") and reward > 0.1:
            return "reward"
        if self.target_id is not None and obs[0] == 0:
            return "target_lost"
        if self.steps and name in ("climb", "balance", "drop"):
            return self._motion_stop(name, velocity)
        return None

    def _motion_stop(self, name, velocity):
        vx, vy, vz = velocity
        self._falling = self._falling + 1 if vy < -0.1 else 0
        if name == "drop" and vy < -2:
            return "dropping"
        # A hop at the crest can look like a fall until we check the height.
        if self._falling >= 5 and (name != "climb" or self._rise < MIN_RISE):
            return "fallen"
        if name == "climb":
            level = self._rise >= MIN_RISE and abs(vy) <= LEVEL
            self._level = self._level + 1 if level else 0
            if self._level >= 3 and np.hypot(vx, vz) <= AT_REST:
                return "plateau"
        return None
