import itertools
import json
import multiprocessing
import random
import time
import traceback
from contextlib import suppress
from pathlib import Path

import numpy as np
import torch

from decision.env import ATOMS, GAMMA, SKILLS, DecisionEnv, play
from decision.ndnf import NDNFPPO


def _work(seed, launch, tasks, results):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    env = agent = None
    for number, arena, weights, greedy in iter(tasks.get, None):
        try:
            if env is None:
                env = DecisionEnv(**launch)
            if weights is None:  # random baseline: any skill that can start
                result = play(env, arena, lambda atoms, mask: rng.choice(np.flatnonzero(mask).tolist()))
                results.put((number, result, [], None))
                continue
            if agent is None:
                agent = NDNFPPO(len(ATOMS), len(SKILLS), len(weights["net"]["conj"]), 0, gamma=GAMMA)
            agent.load_state_dict(weights)
            agent.rollout, agent.episode = [], []
            if greedy:
                result = play(env, arena, lambda atoms, mask: agent.act(atoms, mask, greedy=True))
            else:
                result = play(env, arena, agent.act, agent.observe)
            results.put((number, result, agent.rollout, None))
        except Exception:
            results.put((number, None, [], traceback.format_exc()))
            if env is not None:
                with suppress(Exception):
                    env.close()
            env = None
    if env:
        env.close()


class Simulators:
    def __init__(self, n=5, seed=0, **launch):
        context = multiprocessing.get_context("spawn")
        self.tasks, self.results, self.n = context.Queue(), context.Queue(), n
        self.job_ids = itertools.count()
        self.workers = [context.Process(target=_work, args=(1000 * seed + i, launch, self.tasks, self.results), daemon=True)
                        for i in range(n)]
        for worker in self.workers:
            worker.start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for _ in self.workers:
            self.tasks.put(None)
        for worker in self.workers:
            worker.join(60)
            if worker.is_alive():
                worker.terminate()

    def play(self, arenas, agent=None, greedy=False):
        arenas = iter(arenas)
        waiting = {}
        failures = 0

        def send(arena):
            # A previous play() may still have results in the queue.
            number = next(self.job_ids)
            waiting[number] = arena
            weights = None if agent is None else _snapshot_weights(agent.state_dict())
            self.tasks.put((number, arena, weights, greedy))

        for arena in itertools.islice(arenas, self.n):
            send(arena)
        while waiting:
            number, result, transitions, error = self.results.get(timeout=600)
            if number not in waiting:
                continue
            arena = waiting.pop(number)
            if error:
                failures += 1
                if failures > 10:
                    raise RuntimeError(f"simulators keep failing:\n{error}")
                send(arena)
                continue
            yield arena, result, transitions
            for arena in itertools.islice(arenas, 1):
                send(arena)


def _snapshot_weights(state):
    # The learner can update its tensors before the worker reads the queue.
    snapshot = {}
    for name, value in state.items():
        if isinstance(value, dict):
            value = {key: tensor.clone() for key, tensor in value.items()}
        snapshot[name] = value
    return snapshot


def summary(results):
    families = {}
    for result in results:
        families.setdefault(result["family"], []).append(result["solved"])
    return {
        "solved": float(np.mean([result["solved"] for result in results])),
        "return": float(np.mean([result["return"] for result in results])),
        "decisions": float(np.mean([len(result["trace"]) for result in results])),
        "families": {name: float(np.mean(solved)) for name, solved in sorted(families.items())},
    }


def _training_arenas(arenas, rng):
    families = {}
    for arena in arenas:
        families.setdefault(arena["family"], []).append(arena)
    if not families:
        raise ValueError("training requires at least one arena")
    while True:
        for name in rng.sample(sorted(families), len(families)):
            yield rng.choice(families[name])


def train(simulators, arenas, run, *, updates=100, n_conj=24, seed=0, report=print, **settings):
    run = Path(run)
    run.mkdir(parents=True)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    agent = NDNFPPO(len(ATOMS), len(SKILLS), n_conj, updates, gamma=GAMMA, **settings)
    situations = {}
    recent = []
    decisions = steps = 0
    started = time.time()

    for _, result, transitions in simulators.play(_training_arenas(arenas, rng), agent):
        recent.append(result)
        decisions += len(result["trace"])
        steps += result["steps"]
        for decision in result["trace"]:
            key = tuple(map(int, decision["atoms"])), tuple(map(int, decision["mask"]))
            situations[key] = situations.get(key, 0) + 1
        if not agent.add(transitions):
            continue
        line = {**summary(recent), **agent.log[-1], "update": agent.updates, "episodes": len(recent),
                "decisions": decisions, "steps": steps, "situations": len(situations),
                "minutes": (time.time() - started) / 60}
        with open(run / "progress.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        torch.save(agent.state_dict(), run / "policy.pt")
        (run / "situations.json").write_text(json.dumps([[*key, count] for key, count in situations.items()]))
        report(f"update {agent.updates:3d}  decisions {decisions:6d}  solved {line['solved']:.2f}  return {line['return']:+.2f}  "
               f"entropy {line['entropy']:.2f}  delta {line['delta']:.2f}  {line['minutes']:.1f} min")
        recent = []
        if agent.updates >= updates:
            return agent
