# Perception–Decision–Execution–Feedback

PDEF turns Animal-AI camera observations into a scene graph, selects a skill with a neural DNF-MT policy, executes it and learns from the outcome.

## Implementation guides

[Code notes](CODE_NOTES.md) collects the original docstrings by source file, class and function, including test fixtures and notebook helpers.

| Guide | What to trace |
|---|---|
| [Perception](perception/PERCEPTION.md) | Capture and dataset preparation, detection, identity, uncertainty and graph geometry |
| [Decision](decision/DECISION.md) | Beliefs, preconditions, neural logic, parallel training and rule fidelity |
| [Execution](skills/EXECUTION.md) | Nine policies, the observation vector, actions and stop conditions |
| [Feedback](FEEDBACK.md) | Training rewards, episode limits, a worked trace and duration-aware PPO |

**Start at notebook 05 to use the trained model.** The existing YOLO26 segmentation checkpoint is at
`runs/detector/notebook_yolo26n_seg/weights/best.pt`. Training is optional and disabled by default
in notebook 04. Refactoring Python does not change the trained network, weights, class ordering,
RGB preprocessing, or mask conversion.

```mermaid
flowchart LR
    RGB[Recorded RGB or live observations] --> YOLO[YoloDetector]
    YOLO --> Tracks[Tracker: identity and memory]
    Tracks --> Graph[SceneGraphBuilder: relations and history]
    Graph --> Inspect[Inspect, save or choose a skill]
```

```python
from perception.yolo import YoloDetector
from perception.sources import prerecorded_frames
from perception.ontology import load_ontology
from perception.tracking import Tracker, TrackerConfig
from perception.scene_graph import SceneGraphBuilder, SceneGraphConfig

ontology = load_ontology("configs/ontology.json")
detector = YoloDetector("runs/detector/notebook_yolo26n_seg/weights/best.pt")
tracker = Tracker(TrackerConfig.from_json_file("configs/tracker.json"), ontology)
builder = SceneGraphBuilder(SceneGraphConfig.from_json_file("configs/scene_graph.json"), ontology)

for frame in prerecorded_frames("captures/curriculum_run/rgb/curriculum-0108"):
    detections = detector.detect(frame.image)
    tracks = tracker.update(frame, detections)
    graph = builder.update(frame, tracks)
```

`detect` returns `list[Detection]`, `Tracker.update` returns `list[Track]`, and the graph builder
returns a `Graph`. Use `track.id`, `track.visibility`, `track.existence`, `graph.nodes`, and
`graph.relations`. No base detector, runner callbacks, or serialization inheritance is required.
Batch detection is `detector.detect_batch([image, ...])`; update temporal stages in frame order.

## Setup

Use the existing `venv/`, or create it with Python 3.14:

```bash
python3.14 -m venv venv
source venv/bin/activate
pip install -e ".[ml]"
jupyter lab notebooks/
```

`pyproject.toml` is the dependency manifest. The Python/Unity/Animal-AI baseline remains pinned in
`configs/compatibility.json`. Do not install the unrelated Python-3.10-only `mlagents` trainer.

## Perception notebooks

| Notebook | Purpose |
|---|---|
| [01 — Capture](notebooks/01_process_captures.ipynb) | Inspect synchronized RGB, instance IDs, masks, annotations, and oracle graphs; explicitly enable processing for new captures. |
| [02 — Dataset](notebooks/02_build_yolo26_dataset.ipynb) | Convert captures, split by group, validate, merge external datasets, inspect statistics and class samples. |
| [03 — Augmentation](notebooks/03_augment_dataset.ipynb) | Reproducible training-only transforms, with before/after images and labels. |
| [04 — YOLO](notebooks/04_train_yolo26_detector.ipynb) | Evaluate the trained checkpoint; opt into training/resume or full held-out evaluation. |
| [05 — Detection](notebooks/05_runtime_inference.ipynb) | Load weights, inspect detections/masks, replay explicitly, save/reload, measure latency; live-input example. |
| [06 — Tracking](notebooks/06_tracking.ipynb) | Replay, visibility timelines, seven controlled scenarios, and offline identity evaluation. |
| [07 — Graphs](notebooks/07_scene_graphs.ipynb) | Nodes, relation evidence, macro snapshots, graph drawing, six task fixtures, and temporal plots. |

Notebooks own experiment loops, display code, plots, timing, and reports. Reusable algorithms,
metrics, image overlays, data validation, and geometry stay in Python modules. Run each notebook
from top to bottom. Dataset rebuilding and capture processing are explicit; choose new output
folders for experiments. Runtime writers refuse to replace existing JSON or masks.

## Data you work with

The seven runtime dataclasses live in `perception/types.py`: `Frame`, `Agent`, `Detection`,
`Track`, `Node`, `Relation`, and `Graph`. Boxes and vectors are tuples; scores and functional
beliefs are dictionaries. Masks are boolean arrays at original-image resolution. For overlapping
detections, the highest-confidence object owns the pixel; fully covered objects have no mask.

- **Coordinates:** original-frame xyxy pixel edges, origin top left, x right, y down.
- **Unknown:** `None` is unmeasured; unassigned class mass is `unknown`; omitted relations are not false.
- **Memory:** missed detections retain identity and last observation. `unobservable`, `occluded`,
  `out_of_view`, `lost`, and `terminated` have different meanings and decay rules.
- **Time:** episode changes reset identity/history; indexes and timestamps increase within episodes.
- **Calibration:** image motion and floor-contact depth retain the existing settings. Floor-contact
  distance is unreliable for floating objects, cut-off bottoms, and objects near the horizon.

`perception.io` explicitly saves/loads detections, tracks, and graphs in **version 2.0.0**.
Detection/track masks are separate PNGs beside the JSON. Graph histories are ordinary lists;
`builder.history(macro_only=True)` selects the bounded macro snapshots. Save individual graphs
with `save_graph`; reload with `load_graph`.

Existing version-1 capture, annotation, oracle, ontology, and dataset files remain supported.
Their field validation and explicit codecs live under `perception/privileged_capture/`; the
normal runtime imports none of that package. The old Python contracts, inference CLI, callback
runner, ASP exporter, and speculative policy/plugin interfaces have been removed. Existing
consumers of those Python imports or runtime JSON must migrate to the interfaces above.

## Skills: DUA's nine macro-actions as RL policies

`DUA/` is the baseline (Detect, Understand, Act). Its meta-policy picks one of nine macro-actions
(`DUA/neuro/utils.py: macro_actions`): rotate, observe, climb, collect, interact, explore, balance,
avoid, drop. `skills/` trains each of them as its own small policy, in arenas built only for that
skill, on top of this repository's perception:

```mermaid
flowchart LR
    Unity[Animal-AI arena] --> RGB[camera frame]
    RGB --> Graph[detect → track → scene graph]
    Graph --> Obs[object slots + relation probabilities + own velocity]
    Obs --> Policy[Q-table / DQN / PPO]
    Policy --> Unity
```

The policy never sees pixels or simulator object state. Each object slot is
`[seen, centre_x, bottom_y, width, height]` of a graph node (`seen` is 0.5 when the tracker only
remembers it); relation inputs are graph probabilities such as `more_goals_left`. Rewards and
success checks may use the arena layout and the agent's own position sensor. On a pickup, the
tracker retires a missing goal before building the graph. A goal still detected keeps its track.
For `avoid`, the same left-right transform applies to the observation and the chosen action.

The table reports the original saved runs, except `climb`, which was retrained on 26 December 2026.
The others predate the pickup correction, slalom route reward for `avoid`, and final partial PPO update.

| Skill | In DUA | Learner here | Observation from the graph | Held-out success (random actions) |
|---|---|---|---|---|
| rotate | scripted | tabular Q | most prominent object | 100% (33%) |
| observe | scripted | tabular Q | hazard in view | 100% (20%) |
| climb | PPO on the ramp mask | PPO | ramp and platform slots | 85% (0%), stopping on the platform |
| collect | PPO on the goal mask | DQN | two yellow-goal slots | 87% (50%), about one goal per call |
| interact | PPO on the target box | DQN | green-goal slot | 100% (30%) |
| explore | two PPO nets on the wall box | PPO | wall and goal slots | 97% (0%) |
| balance | PPO on platform mask and goal box | PPO | goal and platform slots | 100% (20%) |
| avoid | PPO on the full image | PPO | goal, two hazard slots, `danger_between`; mirrored | 75% (5%): 100% on single hazards, 0% on the slalom |
| drop | scripted | tabular Q | `more_goals_left` / `more_goals_right` held from the first frame, net turn | 96% (27%) |

Success is the greedy policy on 15 test arenas per curriculum level, none seen in training; the
random baseline uses 5 per level. Budgets are small (3k to 50k environment steps per skill).
What the numbers do not cover:

- **Targets start in view.** `interact` and `collect` begin with their goal visible, as in DUA,
  where finding one is `rotate`'s job. A policy asked to search drove into the fence instead.
- **climb stops on top, most of the time.** Its first version was rewarded for arriving and flew over
  the platform at 13 to 14 units/s. Success now means at rest on the platform, a harder test than
  the 98% that version scored. Run through `SkillExecution`, the agent is still on the platform 10
  steps after the hand-over in 51 of 60 held-out arenas, against 41 of 60 for the old version with
  the old stop rule. It still crosses the crest fast, so an oblique approach can slide off the side.
- **collect takes one goal per call.** Success is DUA's own test (the 50-step call gained reward).
  It collects every goal in 13% of two-goal arenas and never in four- or six-goal ones.
- **avoid fails the slalom.** It passes a hazard on either side but not two barriers in a row.
- **drop is at the perception ceiling**: on its hardest level the graph itself names the right
  side in 87% of arenas, and the policy scores 87%.
- **observe has no blackouts.** Animal-AI 4.3.1's `blackouts` never darken the camera
  observation (measured: no pixel changes), so that half of DUA's action is not trained.

### Skill modules

| File | What is in it |
|---|---|
| `skills/tasks.py` | Per skill: arena generator with curriculum levels, reward signal, success check, observation spec; `make_arenas` writes the YAML |
| `skills/env.py` | `SkillEnv`: one Animal-AI process plus detector, tracker and graph builder, as `reset(arena)` / `step(action)`; `run_episode` |
| `skills/algos.py` | `QTable`, `DQN`, `PPO` share `act` and `observe`. See the [learner tests](tests/unit/test_skill_learners.py) |
| `skills/execution.py` | Shared observation and action transforms, checkpoint loading, and execution of one selected macro in an ongoing episode |

### Execute a skill in an ongoing episode

Load each policy once. Start a fresh `SkillExecution` for each choice and keep the same tracker,
graph builder and simulation. The image supplies only the dimensions for normalizing boxes.

```python
from skills.execution import SkillExecution, load_policy, pickup_classes

policy = load_policy("interact")  # or pass a specific policy.pt as the second argument
call = SkillExecution("interact", policy, target_id=goal_id)
move = call.step(graph, frame.image)

# After sending a move, use the next frame and the actual reward from that step.
tracks = tracker.update(frame, detector.detect(frame.image), collected_classes=pickup_classes(reward))
graph = builder.update(frame, tracks)
move = call.step(graph, frame.image, reward=reward, terminal=terminal)
```

Repeat the last three lines after each action. When `move is None`, read `call.reason`,
`call.steps` (duration), and `call.reward` (net external reward, including penalties).
The decision wrapper also ends an episode on success or a budget limit. A lost explicit target may end a call before
any action. Recheck availability in that case. Use `pickup_classes` only when positive rewards
indicate goal collection. Training reward shaping never enters this feedback.

`interact` can bind a goal ID and `explore` a wall ID. `drop` accepts `side="left"` or
`side="right"` and otherwise uses the initial graph. Stop reasons such as `plateau`,
`fallen`, and `dropping` describe the agent's own motion. For `climb`, `plateau` means risen, level and no
longer sliding, and `fallen` means back near the starting height. They cannot certify arena-specific success.
All skills respect their action budgets, including the 50-step `collect` call.

### Training and evaluation

`SkillEnv` and `DecisionEnv` open a 1200×800 arena window by default. The policy camera
stays at 256×256. For real-time viewing use `SkillEnv(TASK, timescale=1)` or
`DecisionEnv(timescale=1)`. Use `large_window=False` for the compact 32×32 training window.
Window settings take effect when a new Unity process starts.

One notebook per skill in `notebooks/skills/` (`01_rotate` … `09_drop`), each run top to bottom:
generate the arenas, look at them through perception, random baseline, train with the curriculum,
learning curves, held-out test, film strips, save. `make_arenas(name)` writes 50 training arenas
and 15 test arenas per curriculum level under `skills/arenas/<skill>/{train,test}/`, from separate
random streams and checked for overlap. Each run saves `policy.pt` and `results.json` to a new
`runs/skills/<skill>/<timestamp>/`; set `TRAIN = False` to reload the newest policy and only test it.

The notebooks need the Animal-AI 4.3.1 build: `python -m animalai download` puts it in
`~/.animalai/` (about 400 MB) and `AnimalAIEnvironment` finds it there. One environment runs about
27 steps/s, because the detector takes about 25 ms per frame; notebooks pick their own port, so
several can train side by side. Arena colours follow DUA and the competition files (pink ramps,
blue platforms, grey walls): Animal-AI randomises unspecified colours and the detector's
Wall/Ramp labels depend on them.

## Decision: a neuro-symbolic policy over the skills

`decision/` replaces DUA's ILASP meta-policy with a neural DNF-MT actor (Baugh, Dickens & Russo,
AAMAS 2025, [arXiv 2501.03888](https://arxiv.org/abs/2501.03888)): a two-layer network of soft ANDs
and ORs, trained with PPO, whose weights can afterwards be read as rules. The paper has a single
level. Here its actions are the nine trained skills, which stay frozen.

```mermaid
flowchart LR
    Graph[scene graph] --> Atoms[logic atoms + which skills can start]
    Atoms --> NDNF[neural DNF-MT actor]
    NDNF --> Skill[one skill, run to its end]
    Skill -->|feedback, duration| NDNF
    Skill --> Graph
    NDNF -.->|after training| Rules[rules]
```

| Phase | State |
|---|---|
| 1. The algorithm: actor, PPO with the paper's extra losses, rule extraction | done |
| 2. The high-level environment: atoms, skills as options, feedback, multi-skill arenas | done |
| 3. Train on the multi-skill arenas in Animal-AI | done |
| 4. Extract and evaluate the rules; compare with DUA's learned rules, an MLP actor, and random | not started |

| File | What is in it |
|---|---|
| `decision/ndnf.py` | `NeuralDNFMT`, `NDNFPPO` (`act`, `observe`), the `delta` schedule |
| `decision/rules.py` | Prune, threshold, translate: `deterministic` gives rules, `stochastic` gives probabilities per rule body |
| `decision/corridor.py` | The paper's corridor task, to check the algorithm without a simulator |
| `decision/env.py` | `DecisionEnv`: atoms, skill preconditions, `run(skill)`, feedback; `play` runs an episode |
| `decision/tasks.py` | Nine families of arenas that need one to three skills, each with a plan used only for checking; the train, test and final arenas |
| `decision/train.py` | `Simulators` plays episodes in several Animal-AI windows; `train` learns from them |

**Phase 1 result.** With the paper's budget of 100,000 steps, mean return on its corridors
(`notebooks/decision/01_neural_dnf_mt.ipynb`):

| Corridor | Agent sees | Paper | Here |
|---|---|---|---|
| small | state | -3.00 | -3.00, and -3 from the rules alone |
| small | walls only | -9.34 | -8.88 |
| long-11 | state | -4.00 | -4.00, and -4 from the rules alone |
| long-11 | walls only | -17.43 | -16.90 |

The state-visible rows gave the same rules for seeds 0, 1 and 2. The walls-only rows are one seed.

**Phase 2 design** (`notebooks/decision/02_skills_as_options.ipynb`):

- **Atoms** are beliefs of the scene graph (`goal`, `ramp`, `remembered_danger`, `danger_ahead`, ...),
  `on_platform`, and how the last skill ended (`after_climb`, `timed_out`). A false atom means
  "not believed", never "known to be absent".
- **A skill can start** only if its precondition is believed, following DUA's `initiate` rules.
- **A hazard interrupts** `interact`, `collect` and `explore` when it is first noticed on the way, and the
  policy chooses again. This check compares track IDs, so remembering one hazard still allows a second to interrupt.
  An eligible lost hazard supplies a memory slot to the avoidance policy.
- **Episode limits** are 600 policy moves after settling and 12 skill calls. The last move earns feedback.
  An unfinished skill cut short by the move budget reports `step_limit`. A lethal final step overrides earlier pickups.
  The reward denominator uses the goal size written to the arena YAML.
- **Feedback** per skill call is the discounted goal reward as a fraction of what the arena holds,
  minus 1 for dying, minus 0.02 per decision. The future is discounted by `0.997 ** duration`.
- **Differences from the paper:** the precondition mask, the duration-dependent discount, and the
  weight of the mutual-exclusivity loss. The paper's 1e-3 is applied to a sum over 64 samples in
  the authors' code, so the per-sample weight is 0.064.

Fixed plans solve 82 of the 90 test arenas (77 before `climb` was retrained to stop). That shows what the skills can do, and is a reference
for phase 3, not a strict upper bound:

| in_view | behind | hidden | ledge | hazard | hazard_behind | field | sides | summit |
|---|---|---|---|---|---|---|---|---|
| 100% | 100% | 100% | 100% | 90% | 90% | 80% | 60% | 100% |

- **summit:** 10 of 10 here, and 48 of 50 with the 40 training-split ramp arenas included (38 of 50
  with the old `climb`).
- **field, sides:** `collect` takes about one goal per call and sometimes none.
- **hazard:** the detector misses some thin, distant red zones at the start, so `avoid` cannot start at once.

One environment makes about one decision per second (0.7 to 1.1), which sets the cost of phase 3.

**Historical evaluation.** The results below predate the enforced 600-move budget, per-track interruptions,
reward accounting and simulator queue fixes. Six saved final2 policy episodes exceeded 600 moves.
Replaying saved decisions does not measure the corrected controller in Unity.

**Phase 3 result** (`notebooks/decision/03_training.ipynb`): 16,304 decisions in five simulators,
73 minutes, one seed. `delta` reached 1, but discrete rules still require a fidelity check. Arenas solved:

| Arenas | Random allowed skill | Policy | Fixed plan |
|---|---|---|---|
| test (90) | 71% | 94% | 91% |
| **final2 (180)** | 68% | **91%** | 89% |

final2, per family:

| | in_view | behind | hidden | ledge | hazard | hazard_behind | field | sides | summit |
|---|---|---|---|---|---|---|---|---|---|
| Random | 100% | 100% | 75% | 80% | 55% | 70% | 65% | 20% | 45% |
| Policy | 100% | 100% | 100% | 100% | 100% | 100% | 85% | 50% | 85% |
| Fixed plan | 100% | 100% | 95% | 100% | 80% | 85% | 85% | 55% | 100% |

- **What the sets mean:** no layout is shared between train, test, final and final2. The plans and some
  beliefs were debugged on test. Reserve a fresh independent split for the next evaluation. Keep final and final2 for historical comparisons. All sets use the same nine generators, so this shows new layouts, not new kinds of task.
- **Why there are two final sets:** the first policy solved 84% of `final` (random 65%, plans 87%) and died in
  9 of the 30 `hazard` arenas of test and final, because `interact` could not be interrupted. With the
  interruption no run died in test or final2. Retraining added almost nothing: the first policy, given the
  same interruption, solves 163 of the 180 final2 arenas, the new one 164.
- **sides, field:** the policy repeats `rotate` and `collect` until its 12 decisions run out.
- **summit:** in 3 of 20 it reached the top, chose `balance`, fell off, and did not climb again.
- It never chose `observe` or `drop`.

## Where to extend it

| Area | Code |
|---|---|
| Learned segmentation | `perception/yolo.py` — model loading and prediction conversion |
| Observation inputs | `perception/sources.py` — recorded images or live Animal-AI sensors (channel-first or channel-last camera) |
| Identity and memory | `perception/tracking/` — association, decay, termination; offline identity metrics |
| Relations and graph history | `perception/relations.py`, `perception/scene_graph.py` |
| Files and image overlays | `perception/io.py`, `perception/visualize.py` |
| Offline preparation | `perception/privileged_capture/`, `perception/dataset/`, `perception/curriculum.py` |
| Detector evaluation | `perception/detection/` — dataset checks, settings, and reusable sliced metrics |
| Skill policies | `skills/` — a new skill is one arena generator, one reward signal, and one line in `TASKS` |
| High-level policy | `decision/` — a new atom is one line in `ATOMS` and one in `read_atoms` |

To add a relation, implement its calculation in `relations.py`, update the vocabulary/settings as
needed, and add a small fixture assertion. A future policy can consume `Graph` directly. Another
detector only needs to return `Detection` records; introduce an interface when there is a real
second implementation to share it with.

## Verification

```bash
PYTHONPATH=. venv/bin/python -m unittest discover -s tests
```

Tests preserve grouped dataset splits, exports, merging, augmentation, capture identities,
tracking scenarios, graph behavior, serialization, and the privileged/runtime boundary. A small
YOLO regression fixture records the original checkpoint checksums and exact fixed-input CPU
predictions, including mask hashes. Checkpoint/capture-dependent tests skip when those local
artifacts are absent. Tests never download weights or train the detector. The skill tests
exercise arena generation, action transforms, learner updates on synthetic data, macro handoffs,
reward-driven tracking, and inference with available checkpoints. They run without Unity.
Use the skill notebooks for closed-loop evaluation. `tests/unit/test_decision.py` checks the logic
layers, that extracted rules say exactly what the thresholded network computes, a small learning
task, the atoms, the feedback of scripted skill calls, and the training loop, also without Unity.
