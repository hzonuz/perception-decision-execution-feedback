import itertools
import random
from pathlib import Path

from skills.tasks import (SETTLE, avoid_arena, balance_arena, climb_arena, collect_arena, drop_arena,
                          explore_arena, interact_arena, item, write_arena)

ARENAS = Path(__file__).resolve().parents[1] / "runs/decision/arenas"
STEP_LIMIT = 600  # environment steps per episode


def turned(arena, rng):
    start = arena["items"][0]
    heading = start["rotation"] + rng.choice((-1, 1)) * rng.uniform(100, 180)
    return {**arena, "items": [{**start, "rotation": heading}, *arena["items"][1:]]}


def goal_reward(arena):
    return sum(round(i["size"][0], 2) for i in arena["items"] if i["name"].startswith("GoodGoal"))


def summit(rng):
    arena = climb_arena(rng.randint(0, 2), rng)
    platform, height = arena["items"][2], arena["height"]
    goal = item("GoodGoal", (20, height, platform["position"][2] + 2), (1.5, 1.5, 1.5))
    return {**arena, "items": [*arena["items"], goal]}


def sides(rng):
    arena = drop_arena(rng.randint(0, 2), rng)
    left = sum(i["position"][0] < 20 for i in arena["items"] if i["name"] == "GoodGoalMulti")
    right = sum(i["position"][0] > 20 for i in arena["items"] if i["name"] == "GoodGoalMulti")
    return {**arena, "total": 2.0 * max(left, right)}


# family -> (generator, a plan that should work; its last skill is repeated until the episode ends)
FAMILIES = {
    "in_view": (lambda rng: interact_arena(rng.randint(0, 3), rng), ("interact",)),
    "behind": (lambda rng: turned(interact_arena(rng.randint(0, 2), rng), rng), ("rotate", "interact")),
    "hidden": (lambda rng: explore_arena(rng.randint(0, 3), rng), ("explore", "interact")),
    "summit": (summit, ("climb", "interact")),
    "ledge": (lambda rng: balance_arena(rng.randint(0, 3), rng), ("balance",)),
    "hazard": (lambda rng: avoid_arena(rng.randint(1, 2), rng), ("avoid",)),
    "hazard_behind": (lambda rng: turned(avoid_arena(rng.randint(1, 2), rng), rng), ("rotate", "avoid")),
    "field": (lambda rng: turned(collect_arena(rng.randint(0, 1), rng), rng), ("rotate", "collect")),
    "sides": (sides, ("drop", "rotate", "collect")),
}


def make_arena(family, rng):
    generate, _ = FAMILIES[family]
    layout = generate(rng)
    return {"total": goal_reward(layout), **layout, "family": family}


def make_arenas(n_train=40, n_test=10, n_final=20):
    out = {"train": [], "test": [], "final": [], "final2": []}
    for split, count in (("train", n_train), ("test", n_test), ("final", n_final), ("final2", n_final)):
        folder = ARENAS / split
        folder.mkdir(parents=True, exist_ok=True)
        for family in FAMILIES:
            for i in range(count):
                arena = make_arena(family, random.Random(f"decision/{split}/{family}/{i}"))
                path = folder / f"{family}_{i:03d}.yml"
                write_arena(path, arena["items"], STEP_LIMIT + SETTLE)
                out[split].append({**arena, "path": path})
    layouts = {split: {a["path"].read_text() for a in arenas} for split, arenas in out.items()}
    for a, b in itertools.combinations(layouts, 2):
        if layouts[a] & layouts[b]:
            raise ValueError(f"the same arena is in {a} and {b}")
    return out
