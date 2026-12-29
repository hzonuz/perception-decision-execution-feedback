import numpy as np
import torch
from torch import nn

from skills.algos import clipped_policy_loss


class NeuralDNFMT(nn.Module):
    def __init__(self, n_in, n_conj, n_out, delta=0.1):
        super().__init__()
        self.conj = nn.Parameter(torch.randn(n_conj, n_in) * 0.1)
        self.disj = nn.Parameter(torch.randn(n_out, n_conj) * 0.1)
        self.delta = delta
        self.hard_conj = False

    def conjunctions(self, x):
        w = self.conj.abs()
        raw = x @ self.conj.T + self.delta * (w.amax(1) - w.sum(1))
        return torch.where(raw > 0, 1.0, -1.0) if self.hard_conj else torch.tanh(raw)

    def disjunctions(self, c):
        w = self.disj.abs()
        return c @ self.disj.T + self.delta * (w.sum(1) - w.amax(1))

    def forward(self, x):
        return self.disjunctions(self.conjunctions(x))


def policy(raw, mask):
    if not mask.any(dim=-1).all():
        raise ValueError("each decision needs at least one available action")
    return torch.softmax(raw.masked_fill(~mask, -torch.inf), -1)


def delta_at(update, start=0.1, delay=30, every=5, rate=1.1):
    return start if update < delay else min(1.0, start * rate ** ((update - delay) // every + 1))


class NDNFPPO:
    def __init__(self, obs_dim, n_actions, n_conj, updates, *, lr=1e-2, gamma=0.99, lam=0.95, clip=0.3,
                 n_steps=512, epochs=4, batches=8, entropy=0.1, value=1.0, mutex=0.064, disj_reg=0.0,
                 conj_reg=0.0, delta=None):
        self.net = NeuralDNFMT(obs_dim, n_conj, n_actions)
        self.critic = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 1))
        self.params = [*self.net.parameters(), *self.critic.parameters()]
        self.opt = torch.optim.Adam(self.params, lr=lr, eps=1e-5)
        self.lr, self.gamma, self.lam, self.clip, self.n_steps = lr, gamma, lam, clip, n_steps
        self.epochs, self.batches, self.entropy, self.value = epochs, batches, entropy, value
        self.mutex, self.disj_reg, self.conj_reg = mutex, disj_reg, conj_reg
        self.schedule = delta or {}
        self.updates, self.total_updates = 0, updates
        self.net.delta = delta_at(0, **self.schedule)
        self.rollout, self.episode, self.log = [], [], []

    def act(self, obs, mask=None, greedy=False):
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32)
            available = np.ones(len(self.net.disj), bool) if mask is None else np.asarray(mask, bool)
            probabilities = policy(self.net(x), torch.as_tensor(available))
            if greedy:
                return int(probabilities.argmax())
            action = int(torch.multinomial(probabilities, 1))
            self._mask = available.copy()
            self._last = (float(probabilities[action].log()), float(self.critic(x)))
        return action

    def observe(self, obs, action, reward, done, duration=1):
        self.episode.append((obs, self._mask, action, reward, self.gamma ** duration, *self._last))
        if not done:
            return
        transitions = []
        advantage, next_value = 0.0, 0.0
        for obs, mask, action, reward, discount, logp, value in reversed(self.episode):
            advantage = reward + discount * next_value - value + discount * self.lam * advantage
            transitions.append((obs, mask, action, logp, advantage, advantage + value, value))
            next_value = value
        self.episode = []
        self.add(transitions)

    def add(self, transitions):
        self.rollout.extend(transitions)
        ready = len(self.rollout) >= self.n_steps and self.updates < self.total_updates
        if ready:
            self._update()
        return ready

    def _update(self):
        obs, mask, action, logp, adv, ret, old_v = map(np.asarray, zip(*self.rollout))
        mask = torch.as_tensor(mask, dtype=torch.bool)
        action = torch.as_tensor(action, dtype=torch.long)
        obs, logp, adv, ret, old_v = (torch.as_tensor(x, dtype=torch.float32) for x in (obs, logp, adv, ret, old_v))
        self.opt.param_groups[0]["lr"] = self.lr * (1 - self.updates / self.total_updates)
        for _ in range(self.epochs):
            for i in torch.randperm(len(obs)).chunk(self.batches):
                loss, parts = self._loss(obs[i], mask[i], action[i], logp[i], adv[i], ret[i], old_v[i])
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, 0.5)
                self.opt.step()
        self.log.append({**{k: float(v.detach()) for k, v in parts.items()}, "delta": self.net.delta})
        self.rollout, self.updates = [], self.updates + 1
        self.net.delta = delta_at(self.updates, **self.schedule)

    def _loss(self, obs, mask, action, logp, adv, ret, old_v):
        conj = self.net.conjunctions(obs)
        raw = self.net.disjunctions(conj)
        probabilities = policy(raw, mask)
        log_probs = probabilities.clamp_min(1e-8).log()
        chosen_log_probs = log_probs.gather(1, action[:, None])[:, 0]
        ratio = (chosen_log_probs - logp).exp()
        advantages = (adv - adv.mean()) / (adv.std(correction=0) + 1e-8)

        values = self.critic(obs)[:, 0]
        clipped_values = old_v + (values - old_v).clamp(-self.clip, self.clip)

        log_true = nn.functional.logsigmoid(2 * raw)
        log_false = nn.functional.logsigmoid(-2 * raw)
        parts = {
            "policy": clipped_policy_loss(ratio, advantages, self.clip),
            "value": 0.5 * torch.max((values - ret) ** 2, (clipped_values - ret) ** 2).mean(),
            "entropy": -(probabilities * log_probs).sum(1).mean(),
            "mutex": -((probabilities * log_true + (1 - probabilities) * log_false) * mask).sum(1).mean(),
            "disj_reg": (self.net.disj * (6 - self.net.disj.abs())).abs().mean(),  # eq. 6
            "conj_reg": (1 - conj.abs()).mean(),  # eq. 7
        }
        loss = (parts["policy"] + self.value * parts["value"] - self.entropy * parts["entropy"]
                + self.mutex * parts["mutex"] + self.disj_reg * parts["disj_reg"] + self.conj_reg * parts["conj_reg"])
        return loss, parts

    def state_dict(self):
        return {"net": self.net.state_dict(), "critic": self.critic.state_dict(), "delta": self.net.delta}

    def load_state_dict(self, state):
        self.net.load_state_dict(state["net"])
        self.critic.load_state_dict(state["critic"])
        self.net.delta = state["delta"]
