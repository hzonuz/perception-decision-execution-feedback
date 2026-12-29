# Decision

[Perception](../perception/PERCEPTION.md) · [System overview](../README.md) · [Execution](../skills/EXECUTION.md) · [Feedback](../FEEDBACK.md)

The actor chooses one of nine skills. For example, a wall may make `explore` available. Two consecutive sightings of the hidden goal can end that skill, and the next decision may pick `interact`. The same tracker observes both calls.

```mermaid
flowchart TD
    G[Graph and previous outcome] --> A[23 signed beliefs]
    A --> M[Skill preconditions]
    A --> C[Soft conjunctions]
    C --> D[Nine disjunction scores]
    D --> P[Masked probabilities]
    M --> P
    P --> S[Sample or choose the maximum]
    S --> E[Run one frozen skill]
    E --> G
    A -. training .-> V[Value estimate]
    E -. feedback and duration .-> L[PPO update]
    V --> L
    L -. updates .-> C
```

## 1. Turn the graph into beliefs

[read_atoms and available](env.py) define the model interface. Preserve `ATOMS` and `SKILLS` order when loading weights. Each input is $+1$ for a supported belief or $-1$ otherwise. The latter includes insufficient evidence. It does not establish absence in the world.

| Inputs | How the code derives them |
|---|---|
| `goal`, `yellow_goal`, `ramp`, `wall`, `danger` | Take each visible or partly visible object's highest-scoring label at existence ≥ 0.5. Omit the platform underfoot from the wall view. |
| `remembered_goal`, `remembered_danger` | Require no corresponding visible object. Goal memory includes occluded, out-of-view and unobservable objects. Hazard memory also accepts a lost track with existence ≥ 0.5. |
| `goal_on_platform`, `danger_ahead`, `goal_blocked` | Read `on`, `danger_between` and `path_blocked_by` at probability ≥ 0.25. Eligible relation subjects are the agent or a qualifying reward object. |
| `more_goals_left`, `more_goals_right` | Read the corresponding count relation at probability ≥ 0.5. |
| `on_platform` | Combine integrated vertical speed, initial support and current falling speed. |
| Nine `after_…` atoms and `timed_out` | Identify the last call and whether it exhausted its horizon without achieving its objective. Initially all ten are negative. |

The support heuristic checks a wall box whose bottom reaches 97% of image height, top starts at or below 45%, and width spans at least 60%. Let $h$ be height relative to the start, accumulated from $h'=h+0.06v_y$. The platform belief requires $v_y\ge-0.5$ and either $h>0.7$ or initial support with $h>-0.5$. Sensor drift and a wide wall can cause mistakes.

## 2. Separate hand-written constraints from learned choices

| Skill | Any one of these beliefs enables the skill |
|---|---|
| rotate, observe | Always available |
| climb | ramp |
| collect | yellow_goal |
| interact | goal |
| explore | wall |
| balance, drop | on_platform |
| avoid | danger or remembered_danger |

`available` builds the Boolean mask used by policy selection. Low-level calls to `env.run(index)` execute the requested skill directly. When supplying a custom chooser to `play`, check the mask. Fixed plans in [tasks](tasks.py) know the arena family and serve as a diagnostic baseline. The learned actor receives neither the family nor the plan. A strong result can still depend on these preconditions. Include a mask-only baseline when measuring the contribution of learned logic.

```python
import numpy as np
from decision.env import ATOMS, SKILLS, available

atoms = np.array([1 if a == "goal" else -1 for a in ATOMS], dtype=np.float32)
mask = available(atoms)
print([s for s, ok in zip(SKILLS, mask) if ok])
# ['rotate', 'observe', 'interact']
```

This example shows why a correct choice alone is weak evidence of reasoning. The mask has already removed six actions.

## 3. Compute the neural DNF-MT policy

[NeuralDNFMT](ndnf.py) uses an input vector $x$, conjunction weights $W$, disjunction weights $U$ and a schedule parameter $\delta$. For row $j$ and action $a$,

$$
c_j=\tanh\left(W_jx+\delta(\|W_j\|_\infty-\|W_j\|_1)\right),
$$

$$
z_a=U_ac+\delta(\|U_a\|_1-\|U_a\|_\infty),\qquad
\pi(a\mid x,m)=\frac{m_a e^{z_a}}{\sum_b m_b e^{z_b}}.
$$

The implementation masks excluded logits with negative infinity before a stable softmax. It rejects a row with no allowed actions. Mutex-tanh corresponds to $2\pi-1$. During training `act` samples and saves the mask, log probability and critic estimate for `observe`. Greedy evaluation returns the maximum without overwriting this pending transition.

For $W_j=(6,-6)$ and $\delta=1$, the conjunction input is $6x_1-6x_2-6$. Only $(+1,-1)$ gives a positive value. Learned weights have arbitrary magnitudes, so reaching $\delta=1$ alone does not guarantee discrete logic. The default schedule holds 0.1 for 30 updates, then multiplies it by 1.1 every five updates, capped at one. The saved Animal-AI experiment uses 24 conjunctions, a delay of 25 and an interval of two.

## 4. Train and inspect

[Corridor](corridor.py) tests the algorithm without Unity. Special cells reverse the action. With state inputs a deterministic route exists. Observing only walls aliases different interior states. [Notebook 01](../notebooks/decision/01_neural_dnf_mt.ipynb) trains these small examples. [Notebook 02](../notebooks/decision/02_skills_as_options.ipynb) checks the handoff. [Notebook 03](../notebooks/decision/03_training.ipynb) reads stored training curves and evaluations by default.

[Training](train.py) shuffles the family order per round and samples one training arena per family. A worker receives a snapshot of the weights at dispatch. In-flight episodes may finish after an update, so the learner uses stored action log probabilities. Jobs use increasing IDs across batches and retries. Abandoning an iterator can leave work running. A later batch discards its replies. Use one active consumer per simulator pool.

The learner writes `policy.pt`, `progress.jsonl` and `situations.json` into a new run. The notebook records settings and evaluation results. The checkpoint contains actor, critic and schedule value. It omits optimizer state and should be used for inference or analysis rather than exact training resumption. The [feedback guide](../FEEDBACK.md) derives the duration discount and learning objective.

## 5. Extract and evaluate rules

[Rule extraction](rules.py) compares edits against the original network on the supplied situations. Pass the masks alongside the atoms.

1. `deterministic` prunes small weights, tries thresholds, replaces surviving weights with signed sixes and turns conjunctions into sign tests. A further pruning pass preserves previously correct situations. Empty conjunctions evaluate false.
2. `Rules.fires(x, mask)` intersects derived actions with availability. In masked text, supply `available(skill)` facts for allowed skills. A negated empty conjunction still needs that guard. Zero or multiple derived actions count as a disagreement.
3. `stochastic` hardens conjunctions and prints a distribution for each observed conjunction pattern and mask. Probabilities use six decimals with rounding residue assigned to the largest term. New patterns may lack a rule. Measure the maximum probability shift separately from serialization error.

For $N$ situations with derived sets $F_i$, unique fidelity is $\frac1N\sum_i \mathbf{1}[F_i=\{\arg\max_a \pi_i(a)\}]$. A high task score and high fidelity answer different questions.

### Worked checkpoint check

Run from the repository root with the local run present. It only reads training situations.

```python
import json
from pathlib import Path
import torch
from decision import rules
from decision.env import ATOMS, SKILLS
from decision.ndnf import NDNFPPO

folder = Path("runs/decision/20261227-140916")
weights = torch.load(folder / "policy.pt", weights_only=True, map_location="cpu")
agent = NDNFPPO(len(ATOMS), len(SKILLS), len(weights["net"]["conj"]), updates=0)
agent.load_state_dict(weights)
x, masks, counts = zip(*json.loads((folder / "situations.json").read_text()))
program, hard = rules.deterministic(agent.net, x, masks)
print(program.fidelity, program.text(ATOMS, SKILLS))
```

For this checkpoint the rules uniquely reproduce 260 of 288 distinct training situations. The stochastic export has 81 probability heads and a maximum shift of about 0.4835. Correctly normalized heads still differ materially from the actor. Keep the neural policy as the reference. Verify changes with [decision tests](../tests/unit/test_decision.py).
