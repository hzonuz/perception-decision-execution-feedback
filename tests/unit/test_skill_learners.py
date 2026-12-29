import random
import unittest

import numpy as np
import torch

from skills.algos import DQN, PPO, QTable


def episode(agent, greedy):
    position = 0
    score = 0.0
    for step in range(30):
        obs = np.array([position / 5], dtype=np.float32)
        action = agent.act(obs, greedy=greedy)
        position = max(-5, min(5, position + (1 if action == 1 else -1)))
        reward = 1.0 if position == 5 else -0.02
        done = position == 5 or step == 29
        if not greedy:
            next_obs = np.array([position / 5], dtype=np.float32)
            agent.observe(obs, action, reward, next_obs, done)
        score += reward
        if done:
            return score


class LearnerTests(unittest.TestCase):
    def test_learners_reach_the_goal(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        for make in (
            lambda: QTable(2, key=lambda obs: int(obs[0] * 5), eps_decay=0.9),
            lambda: DQN(1, 2, eps_decay_steps=1500, warmup=64),
            lambda: PPO(1, 2, n_steps=256, lr=3e-3),
        ):
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            agent = make()
            with self.subTest(learner=type(agent).__name__):
                for _ in range(300):
                    episode(agent, greedy=False)
                self.assertGreater(episode(agent, greedy=True), 0.9)
