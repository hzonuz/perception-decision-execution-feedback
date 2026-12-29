# Feedback and evaluation

[System overview](README.md) · [Perception](perception/PERCEPTION.md) · [Decision](decision/DECISION.md) · [Execution](skills/EXECUTION.md)

A single simulator reward has three uses. It helps the tracker retire a collected goal, can stop a skill, and contributes to learning. Keeping these uses separate prevents a training-only success check from becoming a policy input.

```mermaid
flowchart TD
    A[Unity move] --> B[Next RGB frame, velocity and reward]
    B --> C[Update tracks and graph]
    B --> D[Raw reward]
    C --> E[Skill stop checks]
    D --> E
    D --> F[Discounted skill feedback]
    E --> G[Duration and outcome]
    G --> H[Next beliefs and mask]
    F --> I[Decision learner]
    G --> I
    D --> J[Single-skill training only]
    K[Arena layout and position] --> J
    J --> L[Shaped reward and success]
```

## 1. Primitive rewards and training labels

[SkillEnv.step](skills/env.py) computes $r_t^{\rm train}=r_t^{\rm Unity}+s_t$. Each [task signal](skills/tasks.py) returns the shaping term, completion flag and success flag separately. A task may report success and continue, as `collect` does after one pickup. Layout and position can label training transitions. [SkillExecution](skills/execution.py) uses graph observations, motion and raw reward during deployment.

Let $\Delta x=x_{\rm new}-x_{\rm old}$ and $[P]$ equal one when condition $P$ holds. For approach shaping, $b$ is the normalized bottom of the visible target or zero if invisible. Suppress the approach term on a pickup because the slot may already contain a different object.

| Skill | Shaping $s_t$ | Training success |
|---|---|---|
| rotate | $-0.02+[\mathrm{centred}]$ | Visible target centred |
| observe | $-0.05[\mathrm{move}\ne(0,0)]+[\mathrm{held}]$ | After 20 steps, alive within 0.5 units of start |
| climb | $\Delta y/H+[\mathrm{standing}]$ | Two consecutive readings at rest within platform bounds |
| collect | $0.5\Delta b$ | Cumulative positive reward above 0.5 |
| interact | $0.5\Delta b$ | Any positive gain |
| explore | $-\Delta D_{\rm detour}/10+[\mathrm{found}]$ | Goal visible twice consecutively |
| balance | $\Delta z/L-[\mathrm{fell}]$ | Any positive gain |
| avoid | $-\Delta D_{\rm route}/10$ | Any positive gain |
| drop | $+1$ on correct landing, $-1$ on wrong landing, otherwise zero | Land on the fuller side |

$H$ is ramp height and $L$ is walkway length. `detour` considers wall ends until the agent passes the wall. `avoid_distance` uses direct distance in single-zone arenas and accounts for both openings in the slalom. These distances rely on training layout. They are never supplied as observation features.

## 2. One skill becomes one decision transition

[DecisionEnv.run](decision/env.py) charges 0.02 per choice. Let $B$ be the arena's reward budget, $d$ the number of moves and $\gamma=0.997$. For raw step reward $r$,

$$
f(r)=
\begin{cases}
r/B & r>0.1\\
-1 & r<-0.5\\
0 & \text{otherwise}.
\end{cases}
\qquad
R_k=-0.02+\sum_{j=0}^{d-1}\gamma^j f(r_j).
$$

The thresholds suppress small movement charges. A pickup includes any small charge on that same step. The arena total scales feedback and determines completion. It never enters the actor's vector. [Arena generation](decision/tasks.py) uses the size written to YAML for goal values. For `sides`, $B=2\max(N_L,N_R)$ because the evaluation counts only the fuller side. This is a task-specific convention.

### Worked trace

Suppose `interact` starts with $B=2$ and receives $(-0.01,-0.01,1.90)$. The last move ends the simulator episode.

| Move | Raw reward | Contribution to decision feedback | Cumulative collected |
|---:|---:|---:|---:|
| 1 | −0.01 | 0 | 0 |
| 2 | −0.01 | 0 | 0 |
| 3 | 1.90 | $0.997^2(1.90/2)$ | 1.90 |

The following calculation mirrors the scoring loop and uses zero-based offsets.

```python
from decision.env import GAMMA, DECISION_COST

rewards = [-0.01, -0.01, 1.90]
budget = 2.0
feedback = -DECISION_COST
for offset, reward in enumerate(rewards):
    if reward > 0.1:
        feedback += GAMMA ** offset * reward / budget
    elif reward < -0.5:
        feedback -= GAMMA ** offset
assert abs(feedback - 0.92430855) < 1e-10
```

The raw skill sum is 1.88. Decision feedback is **0.92430855**, the collected fraction is **0.95**, duration is three and the simulator reason is `terminal`. The episode is solved. [OptionTests](tests/unit/test_decision.py) exercises this example.

## 3. Know which clock stopped

| Boundary | What happens |
|---|---|
| A new hazard appears during `interact`, `collect` or `explore` | Compare current eligible IDs with the set at call start. A second ID can interrupt even if an old hazard remains. Seeing the same ID again does not retrigger. No extra move is sampled. |
| A skill completes or reaches its horizon | Return to the actor if the episode continues. Record `after_<skill>`. An unsuccessful horizon sets `timed_out`. Completing the observation wait counts as achieved. |
| A terminal step gives a large negative reward | End the episode. Both `achieved` and `solved` are false even if earlier pickups crossed the threshold within that call. |
| Collected reward reaches $0.9B$ | At the call boundary, mark solved unless the call ended in death. Simulator termination is unnecessary for this metric. |
| 600 primitive moves or 12 calls | End the episode. The two settling moves are excluded. Move 600 contributes its reward. An unfinished call gets `step_limit` unless terminal, a natural stop or a horizon already explains the last frame. |

`info["reason"]` describes the skill. The returned `done` describes the episode. For example, a horizon may coincide with move 600. Read both values. A reset clears the counters. `record` contains post-action states. The sum of trace durations equals the number of policy moves.

## 4. Learn from variable-length skills

[play](decision/env.py) calls `learn(atoms, action, feedback, done, duration)` once per skill. Its historical `return` metric is $\sum_k R_k$. The learner additionally discounts across calls. Its discounted episode total is $\sum_k\gamma^{\sum_{i<k}d_i}R_k$. Two calls with durations 50 and 1 and feedback 0 and 1 report 1, while the first decision values the second reward at $0.997^{50}\approx0.861$ before applying the advantage estimator.

[NDNFPPO.observe](decision/ndnf.py) processes completed episodes backward. With continuation $D_k=\gamma^{d_k}$ and zero continuation at the episode boundary,

$$
\epsilon_k=R_k+D_k V_{k+1}-V_k,\quad
A_k=\epsilon_k+D_k\lambda A_{k+1},\quad
\hat V_k=V_k+A_k.
$$

The trace factor $\lambda$ applies once per skill. Both time limits count as terminal for high-level training. The critic estimates value from the signed atoms. The clipped PPO policy loss uses normalized advantages and probability ratio $\rho_k=\pi_{\rm new}(a_k)/\pi_{\rm old}(a_k)$,

$$
L_\pi=-\mathbb E\left[\min(\rho_k A_k,\operatorname{clip}(\rho_k,1-c,1+c)A_k)\right].
$$

The decision learner adds a clipped value loss, subtracts weighted entropy and applies a mutex loss. With $q_a=\sigma(2z_a)$ the mutex term is the mean over states of $-\sum_{a:m_a=1}[\pi_a\log q_a+(1-\pi_a)\log(1-q_a)]$. Optional penalties encourage conjunction saturation and disjunction weights near zero or signed six. The [skill PPO](skills/algos.py) uses duration one, ordinary squared value loss and no logic penalties.

## 5. Interpret results and reproduce checks

`train` is for learning. `test` was used for development. `final` and `final2` are historical evaluations on separate layouts from the same generators. Keep those reports frozen. A fresh claim about the changed controller requires a new independent evaluation. Historical runs could exceed the 600-move limit. Replaying saved atoms verifies checkpoint decisions only. It cannot recover the frames a different sequence of actions would produce.

Run the checks from the repository root.

```bash
PYTHONPATH=. venv/bin/python -m unittest discover -s tests
PYTHONPATH=. venv/bin/python -m unittest tests.unit.test_decision tests.integration.test_skill_handoff
```

Inspect failures in order of first divergence. Check frame and track IDs, the signed atoms and mask, the chosen skill, then per-move rewards and durations. When comparing policies, record the checkpoint paths, arena split, seed, number of simulators, horizon rules, interruption settings and how many episodes ended by each limit. Report solved fraction by family alongside step counts, deaths, total feedback and the baseline definition.
