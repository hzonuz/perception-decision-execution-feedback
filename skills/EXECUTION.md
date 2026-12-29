# Execution

[System overview](../README.md) · [Decision](../decision/DECISION.md) · [Feedback](../FEEDBACK.md)

One skill call converts a sequence of graphs into primitive Animal-AI moves. It owns its turn counter, mirror direction, latched relations and motion history. The episode owns the simulator, detector, tracker and graph builder. Reuse those four objects when changing skills so a goal seen by `rotate` can be followed by `interact`.

```mermaid
flowchart TD
    A[Choose a skill] --> B[Start a fresh call]
    B --> C[Read graph and reward]
    C --> D{Terminal or stop condition?}
    D -->|Yes| H[Return reason and duration]
    D -->|No| E[Choose greedy action]
    E --> F[Undo mirroring and send move]
    F --> G[Observe next frame and update graph]
    G --> C
    H --> I{Episode finished?}
    I -->|No| A
    I -->|Yes| J[Reset before the next episode]
```

## 1. Train a skill or run a checkpoint

[SkillEnv](env.py) wraps Animal-AI for training. `reset` loads arena YAML, takes an initial observation, then executes two no-ops to settle the scene. `step` converts the chosen action, advances the shared perception stack and evaluates the task's shaping and success checks. [Task definitions](tasks.py) specify the curriculum and action order. Use a fresh output directory when training.

[SkillExecution](execution.py) runs an existing policy on incoming graphs. `load_policy` accepts an explicit checkpoint or selects the newest timestamped policy for that skill. It checks available metadata against task name, learner, action order and feature names. For a reproducible evaluation pin paths and record the versions of all nine policies. Each call is greedy. No learning happens during the handoff.

```python
from skills.execution import SkillExecution, load_policy

policy = load_policy("interact")
call = SkillExecution("interact", policy)
move = call.step(graph, frame.image)
while move is not None:
    graph, frame, reward, terminal = advance_and_perceive(move)
    move = call.step(graph, frame.image, reward=reward, terminal=terminal)
print(call.reason, call.steps, call.reward)
```

This integration sketch assumes the caller owns `graph`, `frame` and `advance_and_perceive`. [DecisionEnv.run](../decision/env.py) contains the actual loop. The first input has no previous reward. Later inputs must have increasing index and time within the same episode. A finished call rejects another step. For a runnable example without Unity see the [handoff test](../tests/integration/test_skill_handoff.py).

## 2. Reconstruct the observation

`observation` uses image dimensions, graph nodes, relation probabilities and measured velocity. It chooses visible objects first, then the lowest bottom edge in each visibility group. Repeated slots consume distinct IDs. A target ID restricts slot zero for `interact` or `explore`. Missing required velocity is an error.

For box $(x_0,y_0,x_1,y_1)$ and image size $W \times H$, a slot contains

$$
\left[v,\frac{x_0+x_1}{W}-1,\frac{y_1}{H},\frac{x_1-x_0}{W},\frac{y_1-y_0}{H}\right].
$$

Visibility $v$ is 1 for visible or partly visible and 0.5 for memory. A missing slot is five zeros. A lost hazard with existence at least 0.5 still supplies a remembered danger slot. Lost goals remain excluded. A box from $(64,32)$ to $(128,160)$ in a 256-square image gives `[1, -0.25, 0.625, 0.25, 0.5]` when visible.

Append the maximum probability for each requested predicate, zero when missing, then $(v_x,v_y,v_z)/10$ and optionally net turn divided by 15. The feature count is $5S+R+3+T$ for $S$ slots, $R$ relations and turn flag $T$. `observation_names` gives checkpoint order. Zero is a policy encoding for missing evidence. Graph storage retains its uncertainty.

## 3. The nine skills

The table lists deployment behavior. Each horizon counts primitive moves. Simulator termination, a skill's own stop predicate and its horizon are checked before a pending external interruption.

| Skill and notebook | Learner | Inputs before velocity and turn | Width | Horizon | Event that hands control back |
|---|---|---|---:|---:|---|
| [rotate](../notebooks/skills/01_rotate.ipynb) | Q-table | Any object during training, reward objects in decision mode | 9 | 50 | Visible centre within 0.15 of the normalized midline after a move |
| [observe](../notebooks/skills/02_observe.ipynb) | Q-table | Danger | 9 | 20 | Wait through the horizon |
| [climb](../notebooks/skills/03_climb.ipynb) | PPO | Ramp and wall | 14 | 100 | Plateau or fall |
| [collect](../notebooks/skills/04_collect.ipynb) | Double DQN | Two yellow goals, no turn | 13 | 50 | Continue after pickups until the horizon, terminal or interruption |
| [interact](../notebooks/skills/05_interact.ipynb) | Double DQN | Green goal, no turn | 8 | 100 | Positive pickup or lost explicit target |
| [explore](../notebooks/skills/06_explore.ipynb) | PPO | Wall and green goal | 14 | 150 | Goal visible in two consecutive observations or lost explicit wall |
| [balance](../notebooks/skills/07_balance.ipynb) | PPO | Green goal and wall | 14 | 150 | Pickup or fall |
| [avoid](../notebooks/skills/08_avoid.ipynb) | PPO | Green goal, two dangers and `danger_between` | 20 | 150 | Pickup |
| [drop](../notebooks/skills/09_drop.ipynb) | Q-table | Left and right goal-count probabilities | 6 | 40 | Downward speed exceeds 2 units/s or a fall is detected |

**Motion.** `climb` integrates $\Delta h=\sum_t v_{y,t}\Delta t_t$. A plateau requires at least 0.5 units gained, three consecutive elevated readings with $|v_y|\le0.1$, and current horizontal speed $\sqrt{v_x^2+v_z^2}\le1$. Five downward readings below −0.1 signal a fall for balance and drop. Climb also requires the rise to have fallen below 0.5, because a hop near the crest can look like a fall.

**Direction.** `avoid` decides its mirror transform when the first hazard slot is visible. If left, it negates all slot centres, lateral velocity and turn. It swaps left and right actions back before sending the move. The choice stays fixed as objects cross the view. `drop` freezes its initial two probabilities, with an optional explicit side override. Its Q key bins their ordering and net turn.

**Actions.** The two discrete branches are translation and rotation. A zero is idle, translation 1 is forward and 2 backward, rotation 1 is right and 2 left. For example, forward-left is `(1, 2)`. The index within `task["actions"]` is local to the skill. Use `_move` to translate it. An action index from the high-level policy refers to an entirely different list.

## 4. How the learners update

[algos.py](algos.py) provides `act` and `observe` for all three learners. Evaluation uses `greedy=True` and skips `observe`.

- **Q-table.** The task key discretizes the observation. Update $Q(s,a)\leftarrow Q(s,a)+\alpha[y-Q(s,a)]$, with $y=r+\gamma(1-d)\max_b Q(s',b)$ and terminal indicator $d$. Training explores with decaying epsilon and breaks ties randomly. Greedy lookup of an unseen state returns action zero without inserting a row.
- **Double DQN.** Sample transitions from replay. The online network chooses $b^*=\arg\max_b Q_\theta(s',b)$ and the target network evaluates $y=r+\gamma(1-d)Q_{\bar\theta}(s',b^*)$. Optimize smooth L1 loss. Defaults use batch size 64, warmup 300 and target synchronization every 250 environment steps.
- **PPO.** Actor and critic each have two 64-unit tanh hidden layers. Complete episodes produce advantages and returns. The clipped objective is given in [Feedback](../FEEDBACK.md) with duration one for primitive moves. Call `finish()` at an episode boundary to train on a remaining partial rollout.

## 5. Diagnose a failed handoff

First inspect node IDs, visibility and `observation_names`. A missing slot may mean the goal was just collected. Then compare the policy's action index with the physical move, particularly on mirrored hazards. Finally check the stop reason and the feedback trace. A plateau is a sensor estimate, and only the training arena can check the platform boundaries exactly.

For a real-time viewer, construct `SkillEnv(TASKS["avoid"], timescale=1)` or `DecisionEnv(timescale=1)`. The default viewer is 1200 × 800 with a 256 × 256 policy camera. `large_window=False` selects the compact training window. Close the environment in `finally`. [Execution tests](../tests/unit/test_execution.py) cover checkpoint loading and motion. [Skill tests](../tests/unit/test_skills.py) cover slots, mirroring and arena separation.
