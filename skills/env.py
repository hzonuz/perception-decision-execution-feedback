import os
import socket
from pathlib import Path

os.environ.setdefault("GRPC_VERBOSITY", "ERROR")  # keep gRPC's fork notices out of notebook output

import numpy as np
from animalai.environment import AnimalAIEnvironment
from mlagents_envs.base_env import ActionTuple

from perception.ontology import load_ontology
from perception.scene_graph import SceneGraphBuilder, SceneGraphConfig
from perception.sources import FIXED_TIMESTEP_SECONDS, _parse_observation
from perception.tracking import Tracker, TrackerConfig
from perception.types import Frame
from perception.yolo import YoloDetector
from skills.execution import MIRRORED, SkillControl, observation, observation_names, pickup_classes
from skills.tasks import SETTLE

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "runs/detector/notebook_yolo26n_seg/weights/best.pt"
TRACKER_CONFIG = TrackerConfig.from_json_file(ROOT / "configs/tracker.json")
DECISION_PERIOD = 3  # the tracker's ego-motion calibration assumes one frame per decision


class SkillEnv(SkillControl):
    def __init__(self, task, *, port=None, timescale=20, weights=WEIGHTS, large_window=True):
        super().__init__(task)
        self.done = True
        ontology = load_ontology(ROOT / "configs/ontology.json")
        self.detector = YoloDetector(weights)
        self.tracker = Tracker(TRACKER_CONFIG, ontology)
        self.builder = SceneGraphBuilder(SceneGraphConfig.from_json_file(ROOT / "configs/scene_graph.json"), ontology)
        if port is None:
            with socket.socket() as probe:
                probe.bind(("", 0))
                port = probe.getsockname()[1]
        # The viewer and policy camera have independent resolutions.
        self.launch = dict(base_port=port, inference=large_window, resolution=256, useRayCasts=False,
                           decisionPeriod=DECISION_PERIOD, timescale=timescale, targetFrameRate=-1)
        self.unity, self.episodes = None, 0

    def reset(self, arena):
        self.done = True
        self.arena, self.t, self.frames, self.gained = arena, 0, 0, 0.0
        self.episodes += 1
        self.episode = f"{self.task['name']}-{self.episodes}"
        if self.unity is None:  # Unity needs an arena at launch.
            self.unity = AnimalAIEnvironment(arenas_configurations=str(arena["path"]), **self.launch)
            self.behavior = next(iter(self.unity.behavior_specs))
        else:
            self.unity.reset(arenas_configurations=str(arena["path"]))
        self.state = self._perceive(None)
        for _ in range(SETTLE):
            if self.state["terminal"]:
                raise RuntimeError("arena ended before the first skill action")
            self._act((0, 0))
            self.state = self._perceive((0, 0))
        if self.state["terminal"]:
            raise RuntimeError("arena ended before the first skill action")
        self._reset_control()
        self.start = self.state["position"]
        self.state.update(start=self.start, obs=self._encode(self.state["graph"], self.state["image"]))
        self.done = False
        return self.state["obs"]

    def step(self, action):
        if self.done:
            raise RuntimeError("reset the skill environment before stepping")
        move = self._move(action)
        previous = self.state
        self._advance(move)
        self.state["obs"] = self._encode(self.state["graph"], self.state["image"])
        reward, complete, success = self.task["signal"](previous, self.state, self.arena)
        reason = None
        if self.state["terminal"]:
            reason = "terminal"
        elif complete:
            reason = "skill"
        elif self.t >= self.task["horizon"]:
            reason = "horizon"
        self.done = reason is not None
        self.state.update(success=bool(success), reason=reason)
        return self.state["obs"], float(reward + self.state["env_reward"]), self.done, self.state

    def _advance(self, move):
        self._act(move)
        self.t += 1
        self.state = self._perceive(move)
        self.gained += max(0.0, self.state["env_reward"])
        self.state.update(t=self.t, gained=self.gained, start=self.start, move=move)

    def _act(self, move):
        self.unity.set_actions(self.behavior, ActionTuple(discrete=np.array([move], dtype=np.int32)))
        self.unity.step()

    def _perceive(self, move):
        decision, terminal = self.unity.get_steps(self.behavior)
        steps = terminal if len(terminal) else decision
        if len(steps) != 1:
            raise RuntimeError(f"expected one Animal-AI agent, got {len(steps)}")
        image, agent = _parse_observation(steps.obs, move)
        frame = Frame(self.episode, self.frames,
                      self.frames * FIXED_TIMESTEP_SECONDS * DECISION_PERIOD, image, agent)
        self.frames += 1
        reward = float(steps.reward[0]) if move is not None else 0.0
        tracks = self.tracker.update(frame, self.detector.detect(image),
                                     collected_classes=pickup_classes(reward))
        graph = self.builder.update(frame, tracks)
        return {
            "image": image, "tracks": tracks, "graph": graph,
            "position": agent.position, "velocity": agent.velocity,
            "env_reward": reward,
            "terminal": bool(len(terminal)), "t": self.t, "gained": self.gained, "success": False,
        }

    def close(self):
        if self.unity is not None:
            self.unity.close()
            self.unity = None
        self.done = True


def run_episode(env, agent, arena, learn=True, record=False):
    obs = env.reset(arena)
    total = 0.0
    frames = [env.state] if record else []
    while True:
        action = agent.act(obs, greedy=not learn)
        next_obs, reward, done, state = env.step(action)
        if learn:
            agent.observe(obs, action, reward, next_obs, done)
        if record:
            frames.append(state)
        total += reward
        if done:
            break
        obs = next_obs
    return {
        "return": total,
        "success": state["success"],
        "steps": state["t"],
        "gained": state["gained"],
        "level": arena["level"],
        "reason": state["reason"],
        "frames": frames,
    }


def evaluate_levels(env, agent, arenas, per_level=None):
    for level in range(env.task["levels"]):
        chosen = [arena for arena in arenas if arena["level"] == level][:per_level]
        episodes = [run_episode(env, agent, arena, learn=False) for arena in chosen]
        row = {"level": level, "episodes": len(episodes)}
        for metric in ("success", "return", "steps"):
            row[metric] = float(np.mean([episode[metric] for episode in episodes]))
        yield row
