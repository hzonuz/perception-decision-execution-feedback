import math
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

ARENAS = Path(__file__).resolve().parent / "arenas"
PINK, BLUE, GREY = (255, 0, 255), (0, 0, 255), (153, 153, 153)
MOVE = ("forward", "forward_left", "forward_right", "left", "right")
SETTLE = 2  # no-op steps after a reset; see SkillEnv.reset


def item(name, position, size=None, rotation=0, colour=None):
    return {"name": name, "position": position, "size": size, "rotation": rotation, "colour": colour}


def agent(x, y, z, rotation=0.0):
    return item("Agent", (x, y, z), rotation=rotation)


def to_yaml(items, time_limit):
    lines = ["!ArenaConfig", "arenas:", "  0: !Arena", "    passMark: 0", f"    timeLimit: {time_limit}", "    items:"]
    for it in items:
        x, y, z = (round(v, 2) for v in it["position"])
        lines += ["    - !Item", f"      name: {it['name']}", "      positions:",
                  f"      - !Vector3 {{x: {x}, y: {y}, z: {z}}}",
                  f"      rotations: [{round(it['rotation'] % 360, 1)}]"]  # a negative value means "random"
        if it["size"]:
            sx, sy, sz = (round(v, 2) for v in it["size"])
            lines += ["      sizes:", f"      - !Vector3 {{x: {sx}, y: {sy}, z: {sz}}}"]
        if it["colour"]:
            r, g, b = it["colour"]
            lines += ["      colors:", f"      - !RGB {{r: {r}, g: {g}, b: {b}}}"]
    return "\n".join(lines) + "\n"


def write_arena(path, items, time_limit):
    text = to_yaml(items, time_limit)
    if path.exists() and path.read_text() == text:
        return
    with NamedTemporaryFile(mode="w", dir=path.parent, delete_on_close=False) as tmp:
        tmp.write(text)
        tmp.close()
        Path(tmp.name).replace(path)


def polar(x, z, heading, bearing, distance):
    angle = math.radians(heading + bearing)
    return x + distance * math.sin(angle), z + distance * math.cos(angle)


def approach(prev, cur, slot=0):
    if cur["env_reward"] > 0.1:  # just collected it; the slot now holds something else
        return 0.0
    def closeness(state):
        return state["obs"][5 * slot + 2] if state["obs"][5 * slot] == 1 else 0.0
    return 0.5 * float(closeness(cur) - closeness(prev))


def rotate_arena(level, rng):
    heading = rng.uniform(0, 360)
    bearing = rng.choice((-1, 1)) * rng.uniform(*((30, 80), (60, 130), (90, 180))[level])
    x, z = polar(20, 20, heading, bearing, rng.uniform(6, 9 + 3 * level))
    target = rng.choice((
        item("GoodGoal", (x, 0, z), (s := rng.uniform(1, 3), s, s)),
        item("Wall", (x, 0, z), (rng.uniform(3, 6), 3, 1), heading + bearing, GREY),
        item("Ramp", (x, 0, z), (4, 2, 5), heading + bearing + 180, PINK),
    ))
    return {"items": [agent(20, 0, 20, heading), target]}


def centred(obs):
    return bool(obs[0] == 1 and abs(obs[1]) < 0.15)


def rotate_signal(prev, cur, arena):
    success = centred(cur["obs"])
    return -0.02 + success, success, success


def rotate_key(obs):
    return float(obs[0]), int(obs[1] > -0.15) + int(obs[1] > 0.15)  # (seen, left / centre / right)


# Blackouts leave the camera unchanged in Animal-AI 4.3.1.

OBSERVE_STEPS = 20


def observe_arena(level, rng):
    half, height = ((3, 2.5, 1.5)[level], rng.uniform(1, 3))
    lava = 6
    strips = [((20 - half - lava / 2 - 0.1, 0, 20), (lava, 0, 2 * half + 2 * lava)),
              ((20 + half + lava / 2 + 0.1, 0, 20), (lava, 0, 2 * half + 2 * lava)),
              ((20, 0, 20 - half - lava / 2 - 0.1), (2 * half, 0, lava)),
              ((20, 0, 20 + half + lava / 2 + 0.1), (2 * half, 0, lava))]
    return {"items": [agent(20, height, 20, rng.uniform(0, 360)),
                      item("Wall", (20, 0, 20), (2 * half, height, 2 * half), 0, BLUE),
                      *(item("DeathZone", p, s) for p, s in strips)]}


def observe_signal(prev, cur, arena):
    held = cur["t"] >= OBSERVE_STEPS and not cur["terminal"] and math.dist(cur["position"], prev["start"]) < 0.5
    return -0.05 * (cur["move"] != (0, 0)) + held, False, held


def observe_key(obs):
    return bool(obs[0])


AT_REST = 1.0  # units/s of horizontal speed; full throttle on a ramp is about 14
LEVEL = 0.1  # units/s of vertical speed


def climb_arena(level, rng):
    offset, noise = ((1, 0), (4, 10), (6, 25), (8, 40))[level]
    width, height, length = rng.uniform(6 - level, 6), rng.uniform(2, 3), rng.uniform(6, 8)
    ax, az = 20 + rng.uniform(-offset, offset), rng.uniform(3, 6)
    foot = az + rng.uniform(6, 9)  # z of the ramp's low edge
    heading = math.degrees(math.atan2(20 - ax, foot - az)) + rng.uniform(-noise, noise)
    return {
        "items": [agent(ax, 0, az, heading),
                  item("Ramp", (20, 0, foot + length / 2), (width, height, length), 180, PINK),
                  item("Wall", (20, 0, foot + length + 4), (width + 4, height, 8), 0, BLUE)],
        "height": height,
    }


def climb_signal(prev, cur, arena):
    # Require two settled frames to rule out flying over the platform.
    platform = arena["items"][2]
    px, _, pz = platform["position"]
    width, height, length = platform["size"]

    def standing(state):
        (x, y, z), (vx, vy, vz) = state["position"], state["velocity"]
        return (y >= height + 0.3 and abs(x - px) <= width / 2 and abs(z - pz) <= length / 2
                and abs(vy) <= LEVEL and math.hypot(vx, vz) <= AT_REST)

    done = standing(prev) and standing(cur)
    return (cur["position"][1] - prev["position"][1]) / arena["height"] + done, done, done


def collect_arena(level, rng):
    # Start with the yellow goals in view.
    count, spread, far = ((1, 20, 10), (2, 35, 14), (4, 45, 18), (6, 48, 18))[level]
    heading, goals = rng.uniform(-15, 15), []
    while len(goals) < count:
        x, z = polar(20, 12, heading, rng.uniform(-spread, spread), rng.uniform(5, far))
        if all(math.dist((x, z), g) > 3 for g in goals) and 2 < x < 38 and 2 < z < 38:
            goals.append((x, z))
    return {"items": [agent(20, 0, 12, heading), *(item("GoodGoalMulti", (x, 0, z), (1, 1, 1)) for x, z in goals)],
            "total": float(count)}


def collect_signal(prev, cur, arena):
    # A single pickup counts, but the call continues to look for more.
    return approach(prev, cur), False, cur["gained"] > 0.5


def interact_arena(level, rng):
    # The goal starts in view even on the hardest level.
    spread, near, far, small = ((15, 5, 10, 1.0), (30, 5, 14, 1.0), (45, 8, 17, 0.8), (48, 12, 17, 0.6))[level]
    heading, size = rng.uniform(0, 360), rng.uniform(small, 2)
    x, z = polar(20, 20, heading, rng.uniform(-spread, spread), rng.uniform(near, far))
    return {"items": [agent(20, 0, 20, heading), item("GoodGoal", (x, 0, z), (size, size, size))]}


def interact_signal(prev, cur, arena):
    return approach(prev, cur), False, cur["gained"] > 0


def explore_arena(level, rng):
    width = rng.uniform(*((4, 6), (6, 10), (10, 14), (14, 18))[level])
    wx, wz = 20 + rng.uniform(-3, 3), rng.uniform(14, 18)
    ax, az = wx + rng.uniform(-width / 3, width / 3), wz - rng.uniform(6, 9)
    return {
        "items": [agent(ax, 0, az, rng.uniform(-5, 5) * level),
                  item("Wall", (wx, 0, wz), (width, 4, 1), 0, GREY),
                  item("GoodGoal", (wx + rng.uniform(-1, 1), 0, wz + rng.uniform(4, 7)), (1.5, 1.5, 1.5))],
        "wall": (wx, wz, width),
    }


def detour(state, arena):
    x, _, z = state["position"]
    wx, wz, width = arena["wall"]
    gx, _, gz = arena["items"][2]["position"]
    if z >= wz + 1:
        return math.dist((x, z), (gx, gz))
    return min(math.dist((x, z), corner) + math.dist(corner, (gx, gz))
               for corner in ((wx - width / 2 - 2, wz), (wx + width / 2 + 2, wz)))


def explore_signal(prev, cur, arena):
    found = prev["obs"][5] == 1 and cur["obs"][5] == 1  # the goal slot, seen two frames running
    return (detour(prev, arena) - detour(cur, arena)) / 10 + found, found, found


def balance_arena(level, rng):
    width = rng.uniform(*((5, 6), (3, 4), (2.2, 2.8), (1.8, 2.2))[level])
    length, height = 14 + 3 * level, rng.uniform(1.5, 3)
    slack = max(0.0, width / 2 - 0.8) * (level > 0)
    return {
        "items": [agent(20 + rng.uniform(-slack, slack), height, 6, rng.uniform(-6, 6) * level),
                  item("Wall", (20, 0, 5 + length / 2), (width, height, length), 0, BLUE),
                  item("GoodGoal", (20, height, 3 + length), (1.5, 1.5, 1.5))],
        "height": height, "length": length,
    }


def balance_signal(prev, cur, arena):
    fell = cur["position"][1] < arena["height"] + 0.1
    return (cur["position"][2] - prev["position"][2]) / arena["length"] - fell, fell, cur["gained"] > 0


def avoid_arena(level, rng):
    ax, heading = 20 + rng.uniform(-3, 3), rng.uniform(-10, 10)
    gx, gz = 20 + rng.uniform(-4, 4), rng.uniform(26, 32)
    mid = (ax + gx) / 2  # where the straight line to the goal crosses the zones' depth
    side = rng.choice((-1, 1))

    def barrier(side, z):
        # Each barrier leaves one side open.
        inner, outer = mid - side * rng.uniform(1.5, 3), 20 + side * 19.5
        return ((inner + outer) / 2, 0, z), (abs(outer - inner), 0, 3)

    if level == 0:
        zones = [((mid + side * rng.uniform(5, 7), 0, 16), (4, 0, 4))]
    elif level == 1:
        zones = [((mid + rng.uniform(-1, 1), 0, rng.uniform(14, 18)), (rng.uniform(3, 6), 0, rng.uniform(3, 5)))]
    elif level == 2:
        zones = [barrier(side, rng.uniform(14, 18))]
    else:  # slalom: round the first barrier on one side, the second on the other
        zones = [barrier(side, 12), barrier(-side, 22)]
    return {"items": [agent(ax, 0, 5, heading), item("GoodGoal", (gx, 0, gz), (2, 2, 2)),
                      *(item("DeathZone", p, s) for p, s in zones)],
            "goal": (gx, gz)}


def avoid_distance(state, arena):
    x, _, z = state["position"]
    goal = arena["goal"]
    zones = arena["items"][2:]
    if len(zones) == 1:
        return math.dist((x, z), goal)

    # Allow half a unit of clearance for the agent at both corners.
    gates = []
    for zone in zones:
        cx, _, cz = zone["position"]
        width, _, depth = zone["size"]
        side = 1 if cx < 20 else -1
        edge = cx + side * (width / 2 + 0.5)
        for row in (cz - depth / 2 - 0.5, cz + depth / 2 + 0.5):
            if row > z:
                gates.append((edge, row, side))

    # Work backwards from the goal. A shortest path can bend only at a gate.
    costs = {goal: 0.0}
    corners = [(x, z)] + [(edge, row) for edge, row, _ in gates]
    for i in reversed(range(len(corners))):
        start = corners[i]
        costs[start] = min(
            math.dist(start, end) + cost for end, cost in costs.items()
            if _clears_gates(start, end, gates[i:])
        )
    return costs[x, z]


def _clears_gates(start, end, gates):
    x, z = start
    end_x, end_z = end
    for edge, row, side in gates:
        if row >= end_z:
            continue
        crossing = x + (end_x - x) * (row - z) / (end_z - z)
        if side * (crossing - edge) < -1e-9:
            return False
    return True


def avoid_signal(prev, cur, arena):
    return (avoid_distance(prev, arena) - avoid_distance(cur, arena)) / 10, False, cur["gained"] > 0


def drop_arena(level, rng):
    many, few = ((3, 0), (3, 1), (2, 1))[level]
    side = rng.choice((-1, 1))  # -1 = left of the agent
    width, height, goals = rng.uniform(2, 3), rng.uniform(1, 1.5), []
    for direction in [side] * many + [-side] * few:
        while True:
            position = (20 + direction * rng.uniform(5, 15), 0, rng.uniform(14, 32))
            if all(math.dist(position, other) > 4 for other in goals):
                goals.append(position)
                break
    return {
        "items": [agent(20, height, 3), item("Wall", (20, 0, 20), (width, height, 38), 0, BLUE),
                  *(item("GoodGoalMulti", position, (2, 2, 2)) for position in goals)],
        "side": side,
    }


def drop_signal(prev, cur, arena):
    landed = cur["position"][1] < 0.8  # the agent's centre rides at 0.5 on the floor
    correct = landed and (cur["position"][0] - 20) * arena["side"] > 0
    return (1.0 if correct else -1.0) * landed, landed, correct


def drop_key(obs):
    # Bin the turn angle in 30-degree increments.
    left, right = obs[:2]
    direction = int(right > left) - int(left > right)
    turn_bin = round(float(obs[-1]) * 3)
    return direction, max(-3, min(3, turn_bin))


def task(name, algo, arena, signal, slots, horizon, levels, actions=MOVE, relations=(), latch=False, key=None,
         turn=True, mirror=None):
    return {"name": name, "algo": algo, "arena": arena, "signal": signal, "slots": slots, "horizon": horizon,
            "levels": levels, "actions": actions, "relations": relations, "latch": latch, "key": key, "turn": turn,
            "mirror": mirror}


# Horizons are DUA's per-macro time limits (`check(time, N)` in DUA/neuro/weak_logic.py).
TASKS = {t["name"]: t for t in (
    task("rotate", "q", rotate_arena, rotate_signal, ("any",), 50, 3, actions=("left", "right"), key=rotate_key),
    task("observe", "q", observe_arena, observe_signal, ("danger",), OBSERVE_STEPS, 3,
         actions=("stay", "forward", "back", "left", "right"), key=observe_key),
    task("climb", "ppo", climb_arena, climb_signal, ("ramp", "wall"), 100, 4),
    task("collect", "dqn", collect_arena, collect_signal, ("multi", "multi"), 50, 4, turn=False),
    task("interact", "dqn", interact_arena, interact_signal, ("goal",), 100, 4, turn=False),
    task("explore", "ppo", explore_arena, explore_signal, ("wall", "goal"), 150, 4),
    task("balance", "ppo", balance_arena, balance_signal, ("goal", "wall"), 150, 4),
    task("avoid", "ppo", avoid_arena, avoid_signal, ("goal", "danger", "danger"), 150, 4,
         relations=("danger_between",), mirror=1),
    task("drop", "q", drop_arena, drop_signal, (), 40, 3, relations=("more_goals_left", "more_goals_right"),
         latch=True, key=drop_key),
)}


def make_arenas(name, n_train=50, n_test=15):
    spec = TASKS[name]
    out = {"train": [], "test": []}
    for split, count in (("train", n_train), ("test", n_test)):
        folder = ARENAS / name / split
        folder.mkdir(parents=True, exist_ok=True)
        for level in range(spec["levels"]):
            for i in range(count):
                arena = spec["arena"](level, random.Random(f"{name}/{split}/{level}/{i}"))
                path = folder / f"L{level}_{i:03d}.yml"
                write_arena(path, arena["items"], spec["horizon"] + SETTLE + 10)
                out[split].append({**arena, "path": path, "level": level})
    train = {a["path"].read_text() for a in out["train"]}
    if any(a["path"].read_text() in train for a in out["test"]):
        raise ValueError("test arena leaked into train")
    return out


if __name__ == "__main__":
    for name in TASKS:
        arenas = make_arenas(name)
        print(f"{name:9s} {TASKS[name]['algo']:4s} train {len(arenas['train'])} test {len(arenas['test'])}")
