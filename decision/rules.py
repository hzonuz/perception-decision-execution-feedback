import copy
from dataclasses import dataclass

import numpy as np
import torch

from decision.ndnf import policy


@dataclass
class Rules:
    conj: dict  # conjunction -> [(atom index, positive?)]
    disj: dict  # action -> [(conjunction, positive?)], one clause each
    n_actions: int
    fidelity: float = 1.0
    tau: float = 0.0
    masked: bool = False

    def fires(self, x, mask):
        beliefs = np.asarray(x) > 0
        conjunctions = {}
        for index, body in self.conj.items():
            # An empty conjunction is false in the thresholded network.
            matches = np.full(len(beliefs), bool(body))
            for atom, positive in body:
                matches &= beliefs[:, atom] == positive
            conjunctions[index] = matches

        actions = np.zeros((len(beliefs), self.n_actions), bool)
        for action, clauses in self.disj.items():
            for index, positive in clauses:
                actions[:, action] |= conjunctions[index] == positive
        return actions & np.asarray(mask, bool)

    def text(self, atoms, actions):
        def literal(i, sign):
            return atoms[i] if sign else f"not {atoms[i]}"
        named = {j for clauses in self.disj.values() for j, sign in clauses if not sign and len(self.conj[j]) > 1}
        lines = [f"conj_{j} :- {', '.join(literal(*b) for b in self.conj[j])}." for j in sorted(named)]
        for action, clauses in sorted(self.disj.items()):
            name = actions[action]
            for j, sign in clauses:
                if not self.conj[j] and sign:
                    continue
                if j in named:
                    body = [f"conj_{j}" if sign else f"not conj_{j}"]
                else:
                    body = [literal(i, s == sign) for i, s in self.conj[j]]
                if self.masked:
                    body.append(f"available({name})")
                condition = " :- " + ", ".join(body) if body else ""
                lines.append(f"action({name}){condition}.")
        return "\n".join(lines)


def _tensors(x, mask, net):
    x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    if mask is None:
        mask = torch.ones(len(x), len(net.disj), dtype=torch.bool)
    return x, torch.as_tensor(mask, dtype=torch.bool)


def _agreement(net, x, mask, target):
    true = (net(x) > 0) & mask
    return (true.sum(1) == 1) & true.gather(1, target[:, None])[:, 0]


def _prune(net, keeps):
    changed = True
    while changed:
        changed = False
        unused = (net.disj == 0).all(0) & (net.conj != 0).any(1)
        net.conj[unused] = 0.0
        for weights in (net.disj, net.conj):
            for index in sorted(map(tuple, weights.nonzero().tolist()), key=lambda k: abs(float(weights[k]))):
                old = weights[index].clone()
                weights[index] = 0.0
                if keeps(net):
                    changed = True
                else:
                    weights[index] = old


def _threshold(net, tau, both):
    out = copy.deepcopy(net)
    layers = (out.conj, out.disj) if both else (out.conj,)
    for weights in layers:
        weights.copy_(6.0 * weights.sign() * (weights.abs() >= tau))
    out.hard_conj = True
    return out


def _taus(net, both):
    weights = torch.cat([net.conj.flatten(), net.disj.flatten()]) if both else net.conj.flatten()
    return [0.0, *sorted(set(weights[weights != 0].abs().tolist()))]


def _literals(row):
    return [(i, bool(row[i] > 0)) for i in row.nonzero().flatten().tolist()]


@torch.no_grad()
def deterministic(net, x, mask=None):
    x, mask = _tensors(x, mask, net)
    net = copy.deepcopy(net)
    target = policy(net(x), mask).argmax(1)
    net.delta = 1.0
    readable = _agreement(net, x, mask, target)  # where the trained network already reads as one action

    def same(candidate):
        chosen = policy(candidate(x), mask).argmax(1)
        agrees = _agreement(candidate, x, mask, target)
        return torch.equal(chosen, target) and bool(agrees[readable].all())

    def score(tau):
        hard = _threshold(net, tau, both=True)
        return int(_agreement(hard, x, mask, target).sum())

    _prune(net, same)
    tau = max(_taus(net, both=True), key=score)
    net = _threshold(net, tau, both=True)
    kept = _agreement(net, x, mask, target)
    _prune(net, lambda n: bool(_agreement(n, x, mask, target)[kept].all()))

    disj = {a: _literals(row) for a, row in enumerate(net.disj) if row.any()}
    used = {j for clauses in disj.values() for j, _ in clauses}
    conj = {j: _literals(net.conj[j]) for j in sorted(used)}
    fidelity = float(_agreement(net, x, mask, target).float().mean())
    return Rules(conj, disj, len(net.disj), fidelity, tau, masked=not bool(mask.all())), net


def _probability_head(actions, probabilities, mask):
    # Assign the rounding remainder to the largest term so the printed sum is exactly one.
    units = [round(float(p) * 1_000_000) for p in probabilities]
    largest = int(probabilities.argmax())
    units[largest] += 1_000_000 - sum(units)
    return "; ".join(f"{n / 1_000_000:.6f}::action({a})" for a, n, ok in zip(actions, units, mask) if ok)


@torch.no_grad()
def stochastic(net, x, mask=None, tolerance=1e-3, atoms=None, actions=None):
    x, mask = _tensors(x, mask, net)
    net = copy.deepcopy(net)
    target = policy(net(x), mask)
    net.delta = 1.0

    def shift(n):
        return float((policy(n(x), mask) - target).abs().max())
    _prune(net, lambda n: shift(n) <= tolerance)
    net = min((_threshold(net, tau, False) for tau in _taus(net, False)), key=shift)
    allowed = max(tolerance, shift(net))
    _prune(net, lambda n: shift(n) <= allowed)
    atoms = atoms or [f"a_{i}" for i in range(net.conj.shape[1])]
    actions = actions or [str(i) for i in range(len(net.disj))]
    text = _probability_rules(net, x, mask, atoms, actions)
    return text, net, shift(net)


def _probability_rules(net, x, mask, atoms, actions):
    active = net.conjunctions(x) > 0
    patterns = {}
    for index in net.disj.any(dim=0).nonzero().flatten().tolist():
        column = active[:, index]
        if column.any() and not column.all():
            patterns.setdefault(tuple(column.tolist()), index)
    used = list(patterns.values())

    def literal(name, positive):
        return name if positive else "\\+" + name

    lines = []
    for index in used:
        body = [literal(atoms[atom], sign) for atom, sign in _literals(net.conj[index])]
        lines.append(f"conj_{index} :- {', '.join(body)}.")

    masked = not bool(mask.all())
    seen = set()
    probabilities = policy(net(x), mask)
    for values, allowed, distribution in zip(active[:, used].tolist(), mask.tolist(), probabilities):
        key = tuple(values), tuple(allowed)
        if key in seen:
            continue
        seen.add(key)
        head = _probability_head(actions, distribution, allowed)
        body = [literal(f"conj_{index}", value) for index, value in zip(used, values)]
        if masked:
            body.extend(literal(f"available({name})", ok) for name, ok in zip(actions, allowed))
        lines.append(f"{head} :- {', '.join(body) or 'true'}.")
    return "\n".join(lines)
