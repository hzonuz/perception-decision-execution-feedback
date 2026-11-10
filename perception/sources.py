"""
Frame sources: prerecorded images for debugging, and the live Animal-AI observation stream.

Timestamps are simulation time, not wall-clock, so runs are reproducible: Animal-AI's fixed
timestep is 0.02 s (`ProjectSettings/TimeManager.asset`) and the agent decides every
`decision_period` steps, so one observation is `0.02 * decision_period` seconds.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


import json
from perception.types import Agent, Frame

FIXED_TIMESTEP_SECONDS = 0.02
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def prerecorded_frames(
    directory: str | Path,
    *,
    episode_id: str | None = None,
    frame_interval: float = 0.06,
    observations: str | Path | None = None,
) -> Iterator[Frame]:
    directory = Path(directory)
    paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"no {sorted(IMAGE_SUFFIXES)} images in {directory}")
    episode_id = episode_id or directory.name
    recorded = {}
    if observations is not None:
        with Path(observations).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    item = json.loads(line)
                    source = item.get("source", {})
                    if (
                        item.get("schema_version") != "1.0.0"
                        or source.get("source") != "sensor"
                        or source.get("privileged") is not False
                    ):
                        raise ValueError(
                            "replay records require version-1 non-privileged sensor observations"
                        )
                    if item.get("rgb") is not None:
                        key = Path(item["rgb"]["path"]).parts[-2:]
                        if key in recorded:
                            raise ValueError("duplicate replay observation")
                        recorded[key] = item
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        item = recorded.get((directory.name, path.name))
        if item is None:
            yield Frame(episode_id, index, index * frame_interval, rgb)
        else:
            stamp = item["stamp"]
            raw_agent = item.get("agent")

            def vector(v):
                return None if v is None else tuple(v[k] for k in ("x", "y", "z"))

            agent = None
            if raw_agent is not None:
                action = raw_agent.get("recent_action")
                agent = Agent(
                    vector(raw_agent.get("world_position")),
                    vector(raw_agent.get("velocity")),
                    None if action is None else (action["forward"], action["rotate"]),
                    raw_agent.get("health"),
                )
            if (item["rgb"]["height"], item["rgb"]["width"]) != rgb.shape[:2]:
                raise ValueError("recorded image dimensions do not match RGB")
            yield Frame(
                stamp["episode_id"],
                stamp["frame_index"],
                stamp["timestamp_seconds"],
                rgb,
                agent,
            )


def live_frames(
    env: Any,
    *,
    episodes: int = 1,
    max_steps: int = 500,
    seed: int = 0,
    decision_period: int = 3,
    run_id: str = "live",
) -> Iterator[Frame]:
    from mlagents_envs.base_env import ActionTuple

    rng = np.random.default_rng(seed)
    behavior = next(iter(env.behavior_specs))
    dt = FIXED_TIMESTEP_SECONDS * decision_period
    for episode in range(episodes):
        if episode:
            env.reset()
        episode_id = f"{run_id}-{seed}-{episode:03d}"
        action = None
        for step in range(max_steps):
            decision, terminal = env.get_steps(behavior)
            steps = terminal if len(terminal) else decision
            if not len(steps):
                break
            yield Frame(
                episode_id,
                step,
                step * dt,
                *_parse_observation(steps.obs, action),
            )
            if len(terminal):
                break
            action = rng.integers(0, 3, size=2)
            env.set_actions(
                behavior, ActionTuple(discrete=np.array([action], dtype=np.int32))
            )
            env.step()


def _parse_observation(
    obs: list[np.ndarray], action: np.ndarray | None
) -> tuple[np.ndarray, Agent]:
    camera, vector = obs[0][0], obs[-1][0]
    if camera.ndim != 3 or camera.shape[-1] != 3:
        raise ValueError(
            f"expected an (H, W, 3) RGB camera observation, got {camera.shape}"
        )
    if vector.shape != (7,):
        raise ValueError(f"expected 7 vector observations, got {vector.shape}")
    image = (
        camera
        if camera.dtype == np.uint8
        else (np.clip(camera, 0.0, 1.0) * 255).round().astype(np.uint8)
    )
    agent = Agent(
        position=tuple(float(v) for v in vector[4:7]),
        velocity=tuple(float(v) for v in vector[1:4]),
        action=None if action is None else (int(action[0]), int(action[1])),
        health=float(vector[0]),
    )
    return image, agent
