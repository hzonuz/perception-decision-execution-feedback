import random

import numpy as np
import torch

from decision.ndnf import NDNFPPO

ACTIONS = ("left", "right")
#         length, start, goal, special states, conjunctions
SMALL = (4, 0, 3, (1,), 4)
LONG = (11, 7, 3, (5, 6, 7, 8), 11)


class Corridor:
    def __init__(self, layout, walls_only=False):
        self.length, self.start, self.goal, self.special, self.n_conj = layout
        self.walls_only = walls_only
        self.atoms = ["wall_left", "wall_right"] if walls_only else [f"state_{i}" for i in range(self.length)]

    def obs(self, state):
        true = {0} if state == 0 else {1} if state == self.length - 1 else set()
        true = true if self.walls_only else {state}
        return np.array([1.0 if i in true else -1.0 for i in range(len(self.atoms))], np.float32)

    def situations(self):
        return np.unique([self.obs(s) for s in range(self.length) if s != self.goal], axis=0)

    def episode(self, choose, learn=None, limit=50):
        state = self.start
        for t in range(1, limit + 1):
            obs = self.obs(state)
            action = choose(obs)
            move = 1 if action == 1 else -1
            state = min(max(state + (-move if state in self.special else move), 0), self.length - 1)
            done = state == self.goal or t == limit
            if learn:
                learn(obs, action, -1.0, done)
            if done:
                return -t


def train(corridor, steps=100_000, seed=0):
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    agent = NDNFPPO(len(corridor.atoms), 2, corridor.n_conj, updates=steps // 512)
    returns = []
    while agent.updates < agent.total_updates:
        returns.append(corridor.episode(agent.act, agent.observe))
    return agent, returns
