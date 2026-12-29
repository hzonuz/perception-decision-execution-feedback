import random
from collections import defaultdict, deque

import numpy as np
import torch
from torch import nn


def mlp(n_in, n_out, hidden=64):
    return nn.Sequential(
        nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, n_out)
    )


class QTable:
    def __init__(self, n_actions, key, lr=0.2, gamma=0.95, eps=1.0, eps_min=0.05, eps_decay=0.97):
        self.q = defaultdict(lambda: np.zeros(n_actions))
        self.n_actions, self.key = n_actions, key
        self.lr, self.gamma, self.eps, self.eps_min, self.eps_decay = lr, gamma, eps, eps_min, eps_decay

    def act(self, obs, greedy=False):
        if not greedy and random.random() < self.eps:
            return random.randrange(self.n_actions)
        key = self.key(obs)
        if greedy:
            # Evaluation must neither add unseen states nor perturb training RNGs.
            return int(self.q[key].argmax()) if key in self.q else 0
        q = self.q[key]
        return int(np.random.choice(np.flatnonzero(q == q.max())))  # break ties at random

    def observe(self, obs, action, reward, obs2, done):
        state, next_state = self.key(obs), self.key(obs2)
        target = reward + (0.0 if done else self.gamma * self.q[next_state].max())
        self.q[state][action] += self.lr * (target - self.q[state][action])
        if done:
            self.eps = max(self.eps_min, self.eps * self.eps_decay)

    def state_dict(self):
        return {"q": {k: v.tolist() for k, v in self.q.items()}}

    def load_state_dict(self, state):
        rows = {k: np.asarray(v, dtype=float) for k, v in state["q"].items()}
        if any(v.shape != (self.n_actions,) or not np.isfinite(v).all() for v in rows.values()):
            raise ValueError("invalid Q-table action values")
        self.q.clear()
        self.q.update(rows)


class DQN:
    def __init__(self, obs_dim, n_actions, lr=1e-3, gamma=0.97, eps=1.0, eps_min=0.05,
                 eps_decay_steps=6000, buffer=20000, batch=64, target_every=250, warmup=300):
        if batch < 1 or buffer < max(warmup, batch):
            raise ValueError("replay buffer must hold both the warmup and a full batch")
        self.net, self.target = mlp(obs_dim, n_actions), mlp(obs_dim, n_actions)
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.buffer = deque(maxlen=buffer)
        self.n_actions, self.gamma, self.batch = n_actions, gamma, batch
        self.eps, self.eps_min, self.eps_step = eps, eps_min, (eps - eps_min) / eps_decay_steps
        self.target_every, self.warmup, self.steps = target_every, warmup, 0

    def act(self, obs, greedy=False):
        if not greedy and random.random() < self.eps:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            return int(self.net(torch.as_tensor(obs, dtype=torch.float32)).argmax())

    def observe(self, obs, action, reward, obs2, done):
        self.buffer.append((obs, action, reward, obs2, float(done)))
        self.steps += 1
        self.eps = max(self.eps_min, self.eps - self.eps_step)
        if len(self.buffer) < max(self.warmup, self.batch):
            return
        batch = random.sample(self.buffer, self.batch)
        states, actions, rewards, next_states, terminals = (
            torch.as_tensor(np.array(column), dtype=torch.float32) for column in zip(*batch)
        )
        predicted = self.net(states).gather(1, actions.long()[:, None])[:, 0]
        with torch.no_grad():
            best_actions = self.net(next_states).argmax(1, keepdim=True)
            next_values = self.target(next_states).gather(1, best_actions)[:, 0]
            target = rewards + self.gamma * (1 - terminals) * next_values
        loss = nn.functional.smooth_l1_loss(predicted, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        if self.steps % self.target_every == 0:
            self.target.load_state_dict(self.net.state_dict())

    def state_dict(self):
        return self.net.state_dict()

    def load_state_dict(self, state):
        self.net.load_state_dict(state)
        self.target.load_state_dict(state)


def clipped_policy_loss(ratio, advantages, clip):
    objective = ratio * advantages
    clipped = ratio.clamp(1 - clip, 1 + clip) * advantages
    return -torch.min(objective, clipped).mean()


class PPO:
    def __init__(self, obs_dim, n_actions, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2,
                 n_steps=1024, epochs=6, batch=128, entropy=0.01):
        self.pi, self.v = mlp(obs_dim, n_actions), mlp(obs_dim, 1)
        self.opt = torch.optim.Adam([*self.pi.parameters(), *self.v.parameters()], lr=lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.n_steps, self.epochs, self.batch, self.entropy = n_steps, epochs, batch, entropy
        self.rollout, self.episode, self.updates = [], [], 0

    def act(self, obs, greedy=False):
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32)
            logits = self.pi(x)
            if greedy:
                return int(logits.argmax())
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            self._last = (float(dist.log_prob(action)), float(self.v(x)))
        return int(action)

    def observe(self, obs, action, reward, obs2, done):
        self.episode.append((obs, action, reward, *self._last))
        if not done:
            return
        advantage, next_value = 0.0, 0.0
        for obs, action, reward, logp, value in reversed(self.episode):
            advantage = reward + self.gamma * next_value - value + self.gamma * self.lam * advantage
            self.rollout.append((obs, action, logp, advantage, advantage + value))
            next_value = value
        self.episode = []
        if len(self.rollout) >= self.n_steps:
            self._update()

    def finish(self):
        if self.episode:
            raise RuntimeError("finish PPO training at an episode boundary")
        if self.rollout:
            self._update()

    def _update(self):
        obs, act, logp, adv, ret = (torch.as_tensor(np.array(x), dtype=torch.float32) for x in zip(*self.rollout))
        if len(adv) > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(obs)).split(self.batch):
                dist = torch.distributions.Categorical(logits=self.pi(obs[idx]))
                ratio = (dist.log_prob(act[idx]) - logp[idx]).exp()
                policy_loss = clipped_policy_loss(ratio, adv[idx], self.clip)
                value_loss = (self.v(obs[idx])[:, 0] - ret[idx]).pow(2).mean()
                loss = policy_loss + 0.5 * value_loss - self.entropy * dist.entropy().mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*self.pi.parameters(), *self.v.parameters()], 0.5)
                self.opt.step()
        self.rollout, self.updates = [], self.updates + 1

    def state_dict(self):
        return {"pi": self.pi.state_dict(), "v": self.v.state_dict()}

    def load_state_dict(self, state):
        self.pi.load_state_dict(state["pi"])
        self.v.load_state_dict(state["v"])
