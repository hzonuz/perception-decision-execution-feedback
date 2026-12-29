# PDEF code notes

[System overview](README.md) · [Perception guide](perception/PERCEPTION.md) · [Decision guide](decision/DECISION.md) · [Execution guide](skills/EXECUTION.md) · [Feedback guide](FEEDBACK.md)

This reference preserves the 138 original Python docstrings from 47 files as of 29 December 2026. Search for a function, class or filename to find its note. Notebook cell numbers start at one and include Markdown cells.

The wording reflects the code at the time of the move. For current behavior and worked examples, use the guides above.

| Section | Source files | Docstrings |
|---|---:|---:|
| [Perception](#perception) | 16 | 35 |
| [Decision](#decision) | 6 | 37 |
| [Skill execution](#skill-execution) | 4 | 26 |
| [Tests and fixtures](#tests-and-fixtures) | 19 | 38 |
| [Notebook helpers](#notebook-helpers) | 2 | 2 |

[Additional implementation notes](#additional-implementation-notes)

## Perception

### [perception/__init__.py](perception/__init__.py)

**Module**

Animal-AI perception: detect, track and remember, build a scene graph.

### [perception/curriculum.py](perception/curriculum.py)

**Module**

Generate Animal-AI arena configurations that cover the whole ontology.

The captured dataset is class-imbalanced: goals and walls dominate, while ramps, tunnels, decoys,
movable blocks, transparent walls, and the spawner/signboard family are rare or absent. These
arenas exist to fix that — every exact simulator class appears at several distances, in confusable
pairs, under occlusion, and in cluttered scenes.

Output is the same YAML dialect as `competition_configurations/*.yml`: one `!ArenaConfig` document
per file, plus a merged multi-arena file for Unity's `Resources/competition_sample.yaml`, which is
what `AAI3EnvironmentManager.configFile` loads during capture.

**`_tier_solo`**

One class per arena at three distances, so scale is learned without class confusion.

**`_tier_pairs`**

Classes that look alike, side by side, so the detector must separate them.

**`_tier_occlusion`**

Partial visibility: the case the visibility/occlusion slices in evaluation measure.

**`_tier_structures`**

Scenes with vertical structure: ramps onto raised surfaces, corridors, hazard layouts.

**`_tier_clutter`**

Many classes per frame at mixed range — where small and distant objects come from.

**`_boxes_overlap`**

True when two spawn boxes are closer than `separation` on every axis.

Positions are box centres in x/z and the *base* in y, matching Animal-AI: `Prefab.AdjustY`
lifts an object by half its height, so `y` is where the object sits, not its centre.

**`select_competition_configs`**

An even spread of official `<level>-<task>-<variant>.yml` arenas across all ten levels.

**`competition_blocks`**

Lift arenas out of official `competition_configurations/*.yml` files **verbatim**.

The bodies are spliced as text, never re-emitted, so colours, symbol names, spawner parameters
and everything else this module does not model survive untouched. Arenas holding nothing but
the agent are skipped, as are any that recolour a goal — a recoloured goal makes GoodGoal and
BadGoal visually identical, which would poison the detector labels.

Arenas that Unity's YAML reader would reject are skipped as well: a single malformed arena
aborts deserialization of the whole file, and with no config the arena never builds, the agent
never spawns, and Unity reports "Cameras not initialized properly". Fifteen of the official
configs tag `colors:` entries `!Vector3` instead of `!RGB`, which trips exactly that.

**`mistagged_fields`**

`positions`/`sizes` must hold `!Vector3` and `colors` must hold `!RGB`, or Unity throws.

### [perception/dataset/augment.py](perception/dataset/augment.py)

**Module**

Offline, simulation-appropriate geometric augmentation for a built YOLO dataset.

Only transforms with a real camera-geometry counterpart in this simulator are applied: a
horizontal mirror (a left-right flipped arena is an equally valid layout) and a zoom-crop (mimics
standing at a different distance/framing, which happens continuously during real play). No
photometric jitter — Unity renders every frame with fixed lighting and several semantic classes
are defined by exact pixel color (see CLAUDE.md's ontology section); randomizing hue/brightness
would fight that. Only the train split is touched; val/test are left untouched so evaluation
numbers stay comparable to the unaugmented dataset.

New images/labels are added into the existing `images/train/` and `labels/train/` directories
(no separate copy of the dataset), and their metadata is appended to `metadata/train.jsonl`.
`splits.json`/`statistics.json` are left as written by `build_dataset`/`merge_datasets` — they
still describe the pre-augmentation frame counts; the report this function returns is the record
of what augmentation added.

### [perception/detection/evaluation.py](perception/detection/evaluation.py)

**`_recall_by_exact_class`**

Recall keyed by the raw simulator class, independent of how classes are grouped for training.

When the ontology merges several exact classes into one detector-facing semantic class (e.g.
`GoodGoalMulti` covers GoodGoalMulti, GoodGoalMultiBounce, GrowGoal, and ShrinkGoal — pixel-
identical in a single frame, see `configs/ontology.json`), a prediction correctly labelled with
the merged class counts as a match for *any* member. `per_class` reports whether the merged
group is detected at all; this reports whether every member of the group is actually being
found, or whether the merge is quietly starving a rare sibling in favour of a common one.

### [perception/io.py](perception/io.py)

**Module**

Explicit version-2 runtime files. Arrays are PNGs beside their JSON record.

Capture/oracle version-1 codecs belong to privileged_capture, never this module.

### [perception/jsonio.py](perception/jsonio.py)

**`sanitize`**

Make numpy/torch scalars and non-finite floats JSON-safe; non-finite becomes null.

### [perception/privileged_capture/codec.py](perception/privileged_capture/codec.py)

**Module**

Explicit readers for version-1 capture and oracle JSON; no runtime type reflection.

### [perception/privileged_capture/models.py](perception/privileged_capture/models.py)

**Module**

Data records for the existing Unity capture/oracle file formats only.

**`BernoulliBelief`**

A probability of true; ``None`` explicitly means unknown.

### [perception/relations.py](perception/relations.py)

**Module**

Relation calculations: calibrated geometry, temporal evidence, and task heuristics.

Frames of reference. Image relations (`left_of`, `right_of`, `above`, `below`, `overlaps`, `on`,
`occludes`) are egocentric, in the agent's current view, between *visible* nodes only. Metric
relations (`near`, `far`, `adjacent`, `moving_toward`, `moving_away`) use a floor-contact distance:
Animal-AI's camera has zero pitch at `camera_height`, so a box whose bottom edge sits `v - cy` rows
below the horizon rests `z = camera_height * f / (v - cy)` ahead, `x = (u - cx) * z / f` to the side.
Checked on the curriculum captures: median error <= 10% from 5 to 20 units, so every distance
carries +-`depth_relative_error`. It is unknown (and the relation omitted) when the box bottom is
cut by the frame or within `depth_min_rows_below_horizon` of the horizon, and it is wrong for
objects not resting on the floor.

Every relation is emitted only when it holds with probability >= `min_relation_probability`;
nothing is ever asserted false, and a relation whose inputs are unknown is omitted. Probabilities
multiply the endpoints' existence beliefs; heuristic ones also multiply the functional-type belief
(collectable, harmful, barrier, support) derived from the node's class distribution.

The engine is stateful only for temporal relations (distance history, what a node disappeared
behind, when it was last seen) and resets on a new episode.

**`_on`**

`top` rests on `base`: its bottom edge sits in the upper band of `base`, it is centred over
it, sticks out above it, is narrower, and `base` can support things.

**`_front_cover`**

The visible node nearer than `node` (lower bottom edge) that covers most of its box.

**`_p_more`**

P(#left > #right), P(#right > #left) for independent Bernoulli goals (exact convolution).

**`_prob_below`**

P(d < threshold) with d uniform on [lo, hi].

### [perception/scene_graph.py](perception/scene_graph.py)

**Module**

Build probabilistic scene graphs from flat tracker snapshots.

### [perception/sources.py](perception/sources.py)

**Module**

Frame sources: prerecorded images for debugging, and the live Animal-AI observation stream.

Timestamps are simulation time, not wall-clock, so runs are reproducible: Animal-AI's fixed
timestep is 0.02 s (`ProjectSettings/TimeManager.asset`) and the agent decides every
`decision_period` steps, so one observation is `0.02 * decision_period` seconds.

### [perception/tracking/evaluation.py](perception/tracking/evaluation.py)

**Module**

Offline identity evaluation of tracker output against capture instance IDs.

Evaluation only: the capture frames it takes are privileged ground truth, so this module is never
used on the runtime path. Each frame, tracks that were matched to a detection are paired greedily
with ground-truth objects (IoU >= `min_iou`, visibility >= `min_visibility`). Per ground-truth
instance it counts the distinct track IDs it received; an ID switch is a change of track ID
between consecutive matches, classified by what happened to the previous track.

### [perception/tracking/tracker.py](perception/tracking/tracker.py)

**Module**

Multi-object tracker and temporal object memory over flat detection records.

Per frame: predict every track with constant image-space velocity plus the caller's
`camera_shift` (ego-motion: how static scene content moved in the image), associate greedily (1) by IoU
with the predicted box, then (2) re-identify leftover detections against unmatched tracks by class
similarity and distance to the last-seen or predicted box (sizes within `max_scale_change`), then
decide each track's state. Both stages are class-gated: a detection of another class can only take
over a track at `relabel_iou` overlap. An unmatched detection overlapping an assigned one that much
is a duplicate and starts no track. Velocity is only measured between two un-truncated sightings.


    matched                    VISIBLE, or PARTIALLY_VISIBLE when truncated by the frame edge or
                               covered by a nearer detection (>= partial_coverage)
    frame unobservable         UNOBSERVABLE: no miss counted, existence x unobservable_decay (1.0)
    predicted mostly off-frame OUT_OF_VIEW, existence x out_of_view_decay; also when last seen cut
                               by the frame edge (it most likely left through it)
    covered by a nearer object OCCLUDED with `occluder_track_id`, existence x occluded_decay
    large, in view, gone       TERMINATED after `termination_misses` frames, only for tracks whose
                               class belief is mostly `terminable_classes` (e.g. goal collected)
    otherwise                  LOST (unexplained miss), existence x lost_decay

A miss never deletes a track by itself: it is archived only once existence < archive_existence
after >= min_misses_to_archive consecutive observable misses. A match after any non-visible state
is a REAPPEARED lifecycle event. Archived/terminated tracks are reported once more, then dropped.

"Nearer" uses the ground-contact proxy: on a floor seen from an upright camera, a lower box bottom
edge is closer. `relative_depth` reports that proxy, `1 - y_max / height` (0 = at the camera's feet,
larger = farther); it is wrong for objects not resting on the floor. `image_velocity` has the given
`camera_shift` removed; ego-motion that is not passed in (forward motion, uncalibrated turns) stays
in it.

**`collectable_classes`**

Semantic classes with a `collectable` member: the ones that vanish when the agent takes them.

**`action_camera_shift`**

Ego-motion from the agent's own last action (Animal-AI rotate: 1 = right, 2 = left).
Turning right moves the scene left. Unknown action = no shift.

**`is_blackout`**

Animal-AI blackouts render the frame (near) black: nothing is observable, so nothing is missed.

**`Tracker`**

Stateful across frames of one episode; a new `episode_id` starts a fresh set of IDs.

`terminable_classes` are the classes that can disappear for good when observed (see
`collectable_classes`); without them only `terminate()` ends a track.

**`_class_similarity`**

Cosine similarity over known classes; 1.0 when either side has no class evidence (unknown
is not a contradiction).

### [perception/types.py](perception/types.py)

**Module**

The runtime's data: pixels, detections, tracks, and scene graphs.

Boxes are original-image xyxy pixels; vectors are tuples. None means unmeasured.
Class scores retain unassigned probability as `unknown`, never as a guessed class.

### [perception/visualize.py](perception/visualize.py)

**Module**

Reusable image overlays; experiment plots live in their notebooks.

### [perception/yolo.py](perception/yolo.py)

**`detection_from_result`**

Convert Ultralytics outputs, preserving same-anchor grouping and mask ownership.

## Decision

### [decision/corridor.py](decision/corridor.py)

**Module**

The paper's Switcheroo Corridor (section 4.1), to check the algorithm against published numbers.

Walk to the goal at -1 per step; in the special states left and right are swapped. Seeing the state
number, the best policy is deterministic. Seeing only the walls, it has to be stochastic.

**`train`**

The paper's budget and settings; about 25 seconds.

### [decision/env.py](decision/env.py)

**Module**

Translate graph beliefs into skill choices and return one transition per call.

**`underfoot`**

A platform the agent stands on fills the bottom of the view and stays below the horizon.

**`read_atoms`**

The truth value of every atom in ATOMS, as +1 / -1.

**`available`**

Which skills can start: the mask for `NDNFPPO.act`.

**`hazard_ids`**

Remember each threat independently so an old one cannot hide a new one.

**`goals_only`**

Keep rotate from stopping at the first wall.

**`DecisionEnv`**

`SkillEnv` supplies Animal-AI and perception; its own task is never used for control.

**`DecisionEnv.run`**

Execute one skill. Duration counts only moves actually sent to Animal-AI.

**`play`**

One episode. `choose(atoms, mask)` returns a skill index; `learn` is `NDNFPPO.observe`.

### [decision/ndnf.py](decision/ndnf.py)

**Module**

Neural DNF-MT actor and duration-aware PPO. See DECISION.md for the equations.

**`NeuralDNFMT.disjunctions`**

Raw disjunction outputs: `> 0` reads as true, softmax over them gives the policy.

**`policy`**

Action probabilities, (mutex-tanh + 1) / 2, which is the softmax over available actions.

**`delta_at`**

The paper's schedule: hold `start` for `delay` updates, then grow by `rate` every few.

**`NDNFPPO`**

PPO with a neural DNF-MT actor and an MLP critic. Same interface as `skills.algos.PPO`,
plus the mask and the per-transition discount. Updates itself every `n_steps` transitions.

Defaults are the paper's corridor settings. `mutex` weighs the loss that makes exactly one
disjunction true. The paper lists 1e-3, but the authors' code sums that loss over a 64-sample
minibatch where the paper's formula is per state, so the same strength is 0.064 here.

**`NDNFPPO.observe`**

`reward` is what the action earned in total; `duration` is how many steps it took.

**`NDNFPPO.add`**

Take transitions from another process's `rollout`; update when there are enough.

### [decision/rules.py](decision/rules.py)

**Module**

Extract approximate rules and measure agreement on supplied observations.

**`Rules.fires`**

Which actions the rules derive, by plain logic on the atoms; no network involved.

**`_agreement`**

Per situation: is `target` the only action whose disjunction is true? That is what the rules
will say, and it is stricter than being the most probable action.

**`_prune`**

Drop every weight the policy can do without: disjunctions first, then conjunctions, until none is left.

**`deterministic`**

Rules for the greedy policy, and the thresholded network they were read from.

**`stochastic`**

The action distribution as ProbLog text, and the network (hard conjunctions) behind it.
`shift` is the largest change of any action probability that thresholding caused.

### [decision/tasks.py](decision/tasks.py)

**Module**

Multi-skill arenas and diagnostic plans. Only the evaluator sees the family.

**`turned`**

The same arena with the agent facing away from what it needs.

**`goal_reward`**

What Animal-AI pays for everything that can be collected: each goal pays its size.

**`summit`**

A goal at the far end of the platform behind a ramp.

**`sides`**

Goals on both sides of a divider the agent stands on; stepping off is final, so only the
fuller side counts.

**`make_arenas`**

Generate separate layouts for training, development and two historical evaluations.

### [decision/train.py](decision/train.py)

**Module**

Play complete episodes in parallel and update one shared learner.

**`Simulators`**

`n` worker processes, each with its own Animal-AI window. Use as a context manager.

**`Simulators.play`**

Yield `(arena, result, transitions)` as episodes finish. Without an agent, skills are
chosen at random. `arenas` may be endless; episodes still running are dropped when the caller stops.

**`_plain`**

Clone weights before queueing so a learner update cannot change an in-flight job.

**`summary`**

Solved fraction, overall and per family.

**`_training_arenas`**

Sample one layout per family before starting the next round.

**`train`**

PPO on endless random training arenas. Writes `policy.pt` and one `progress.jsonl` line per
update to the new folder `run`, plus every situation the policy met, which rule extraction needs.

## Skill execution

### [skills/algos.py](skills/algos.py)

**Module**

Skill learners with a shared act/observe interface.

**`QTable`**

Tabular Q-learning. `key(obs)` turns the observation vector into a hashable state.

**`DQN`**

DQN with a replay buffer and a target network (double-Q target).

**`PPO`**

Clipped PPO with GAE for a flat discrete action set. Updates itself every `n_steps`.

**`PPO.finish`**

Train on the final short rollout before evaluating or saving.

### [skills/env.py](skills/env.py)

**Module**

Animal-AI adapter shared by skill training and the decision environment.

**`SkillEnv.reset`**

`arena` is one entry from `skills.tasks.make_arenas`: a YAML path plus its layout.

**`SkillEnv._advance`**

Count one policy move. Settling frames in reset stay outside the budget.

**`run_episode`**

Play one arena. With `learn`, the agent explores and trains; otherwise it acts greedily.

### [skills/execution.py](skills/execution.py)

**Module**

Execution of a selected skill on an existing stream of scene graphs.

No arena, detector, simulator or high-level decision logic is needed here.

**`observation`**

Flatten a scene graph into the policy's input vector.

**`observation_names`**

Labels for the observation vector, in order.

**`SkillControl`**

Observation and action transforms shared by training and deployment.

**`SkillControl._canonical`**

Choose the mirror direction once so a moving target cannot flip the controls.

**`pickup_classes`**

Only use with arenas where positive external rewards indicate goal pickups.

**`load_policy`**

Load one existing notebook checkpoint for inference, without starting Unity.

**`SkillExecution`**

One macro call. Reuse the policy but create a new call for every decision.

Supply the starting graph, then each resulting graph with the raw step
reward. A None move hands control back to the caller. Stop reasons are
sensor events, not the training arena's privileged success labels.

**`SkillExecution.step`**

Consume the last move's reward before deciding whether to send another move.

### [skills/tasks.py](skills/tasks.py)

**Module**

Curricula and training rewards for nine skills.

The detector relies on consistent ramp and wall colours. Heading zero faces +z.

**`write_arena`**

Replace complete YAML files atomically. Unity may already be reading this directory.

**`polar`**

A point `distance` away at `bearing` degrees right of an agent at (x, z) facing `heading`.

**`approach`**

Shaping from perception alone: the target's bottom edge drops in the image as it gets closer.

**`detour`**

Remaining path length to the goal going round the nearer end of the wall.

**`avoid_distance`**

Training potential. On the slalom, route through both fence openings.

**`task`**

The order of slots, relations and actions is part of the checkpoint format.

**`make_arenas`**

Write one task's arenas and return {'train': [...], 'test': [...]}; each entry is the
generator's layout plus `path` and `level`. Train and test use separate random streams.

## Tests and fixtures

### [tests/__init__.py](tests/__init__.py)

**Module**

Project test package.

### [tests/helpers.py](tests/helpers.py)

**Module**

Deterministic contract fixtures.

### [tests/integration/__init__.py](tests/integration/__init__.py)

**Module**

Integration tests.

### [tests/integration/test_capture_processor.py](tests/integration/test_capture_processor.py)

**`CaptureProcessorIntegrationTests.test_out_of_range_visibility_fraction_is_clamped_not_rejected`**

A mask colour collision can push Unity's visible/amodal pixel ratio past 1.0.

### [tests/integration/test_skill_handoff.py](tests/integration/test_skill_handoff.py)

**Module**

Exercise the selector/executor boundary on a scripted stream, without Unity.

### [tests/integration/test_tracking_demo.py](tests/integration/test_tracking_demo.py)

**Module**

The trained checkpoint on a held-out recorded episode; no oracle input.

### [tests/scenes.py](tests/scenes.py)

**Module**

Synthetic scene fixtures (`tests/fixtures/scenes/*.json`) -> detections -> tracks -> scene graphs.

A scene is 256x256 with the Animal-AI horizon at row 128, so floor-contact distances are
meaningful. Each object has keyframed xyxy boxes (linear in between, held after the last one;
absent outside `from`..`until`), a class `label` and detector `score`. `occluded_by` clips the object's
detection to the part not covered by that nearer object and drops it when fully hidden;
`missing` lists [first, last] frame ranges where the detector misses the object (the frame is
still observable); `unobservable` lists [first, last] frame ranges passed to the tracker as
blackouts. Scene-graph fixtures live in `tests/fixtures/scenes/`, tracker-only scenarios in
`tests/fixtures/tracking_scenes/`.

**`_visible_part`**

`box` minus the horizontal span of `cover` (occluders here are taller than what they hide).

**`scene_image`**

Filled keyframed boxes, farthest first; detector dropouts do not erase scene objects.

**`scene_frames`**

Yields `(Detection, observable)` per frame.

**`run_tracking_scene`**

Returns (scene, track frames) for a `tests/fixtures/tracking_scenes/` scenario.

**`run_scene`**

Returns (scene, track frames, snapshots, builder) using the repository configs.

### [tests/unit/__init__.py](tests/unit/__init__.py)

**Module**

Unit tests.

### [tests/unit/test_class_samples.py](tests/unit/test_class_samples.py)

**`ClassSamplesTests.test_extreme_close_up_is_not_picked_over_a_clearly_visible_instance`**

A point-blank, frame-filling instance is the least recognizable view — must lose.

### [tests/unit/test_curriculum.py](tests/unit/test_curriculum.py)

**`_ArenaLoader`**

Animal-AI's YAML dialect uses tags the C# reader understands; map them to plain mappings.

**`CurriculumTests.test_unspawnable_classes_are_never_placed`**

A class the project cannot render or register would silently produce an empty arena.

**`CurriculumTests.test_task_arenas_alone_cover_every_spawnable_class`**

The 20 hand-designed arenas must spawn every usable object without the generated tiers.

**`CurriculumTests.test_infeasible_arena_is_rejected`**

Two solid objects in one spot means the second never spawns, so refuse to emit it.

**`CurriculumTests.test_reward_inside_a_hazard_is_rejected`**

A goal standing in a DeathZone cannot be reached, so the arena teaches nothing.

**`CurriculumTests.test_no_empty_arena_survives_the_merge`**

An arena with nothing but the agent costs a capture episode and yields no labels.

**`CurriculumTests.test_no_goal_is_recoloured`**

Recolouring a goal makes GoodGoal and BadGoal visually identical in the labels.

**`CurriculumTests.test_merged_config_has_no_tag_unity_would_reject`**

`colors` must hold !RGB and `positions`/`sizes` !Vector3.

YamlDotNet throws `InvalidCastException: Object must implement IConvertible` otherwise, and
one bad arena aborts the whole file — no arena builds, no agent spawns, and Unity reports
"Cameras not initialized properly".

**`CurriculumTests.test_official_arena_holding_only_unspawnable_objects_is_skipped`**

Such an arena would render blank, costing a capture episode for no annotations.

**`CurriculumTests.test_checked_in_unity_sample_matches_the_generator`**

`competition_sample.yaml` is generated; regenerate it instead of hand-editing.

### [tests/unit/test_dataset_merge.py](tests/unit/test_dataset_merge.py)

**`_external_source`**

A three-arena YOLO export: box-only labels plus one polygon label.

### [tests/unit/test_decision.py](tests/unit/test_decision.py)

**Module**

The high-level module without Unity: logic layer, learner, rule extraction, atoms, arenas.

**`OptionTests`**

`DecisionEnv.run` on scripted frames: feedback, duration and hand-over between skills.

**`TrainTests`**

`decision.train` without Unity: the worker loop runs here on plain queues.

### [tests/unit/test_detector_training.py](tests/unit/test_detector_training.py)

**`DetectorTrainingTests.test_unknown_visibility_lands_in_the_unknown_bucket`**

Merged external labels carry explicit nulls; unknown must not crash or count as 0.0.

**`DetectorTrainingTests.test_recall_by_exact_class_exposes_a_starved_sibling_a_merged_class_hides`**

configs/ontology.json merges GoodGoalMulti/GoodGoalMultiBounce/GrowGoal/ShrinkGoal into
one detector class 'GoodGoalMulti' because they are pixel-identical. per_class recall for
that merged class can look perfect while one rare sibling is never actually found —
recall_by_exact_class is what catches that.

### [tests/unit/test_execution.py](tests/unit/test_execution.py)

**Module**

Execution contracts, with no Unity process or training data required.

### [tests/unit/test_inference.py](tests/unit/test_inference.py)

**`FakeEnv`**

Minimal ML-Agents surface: camera obs + 7-float vector obs, terminal after N steps.

### [tests/unit/test_notebooks.py](tests/unit/test_notebooks.py)

**`NotebookTests`**

The notebooks are the pipeline entry points; keep them loadable and parseable.

### [tests/unit/test_scene_graph.py](tests/unit/test_scene_graph.py)

**`named`**

fixture object name -> node id, matched on the first frame each track appears.

### [tests/unit/test_skill_learners.py](tests/unit/test_skill_learners.py)

**Module**

Check that each learner can solve the same small, deterministic control task.

### [tests/unit/test_tracking.py](tests/unit/test_tracking.py)

**Module**

Deterministic synthetic scenarios for the tracker (200x160 frames, 0.06 s per frame).

**`detections`**

objects: (box, {label: score}) with masks drawn as the box; off-frame parts are clipped.

**`TrackingFixtureTests`**

The JSON scenarios shown in notebooks/06_tracking.ipynb: expected state per track and frame
(V visible, p partial, O occluded, > out of view, ? lost, # unobservable, X terminated, . absent).

## Notebook helpers

### [notebooks/decision/02_skills_as_options.ipynb](notebooks/decision/02_skills_as_options.ipynb)

**`follow (cell 9)`**

Choose by a fixed plan; fall back to rotate when the planned skill cannot start.

### [notebooks/decision/03_training.ipynb](notebooks/decision/03_training.ipynb)

**`follow (cell 9)`**

Choose by a fixed plan; fall back to rotate when the planned skill cannot start.

## Additional implementation notes

These details came from longer inline comments in the source. They explain constraints that can be easy to miss when changing the simulator or the dataset.

### [perception/curriculum.py](perception/curriculum.py)

Classes the checked-in Unity project cannot actually spawn. Putting one of these in an arena
produces an object that is invisible, uncollidable, or missing altogether — which is how an
arena ends up looking empty. Verified against this checkout:

  CylinderTunnel, CylinderTunnelTransparent
      Their mesh is `Assets/Materials/Prefabs/Cylinder.blend`. Unity can only import `.blend`
      files when Blender is installed locally, and it is not, so the mesh imports empty: the
      renderer has zero bounds, the MeshCollider has no geometry, and the capture records
      `dimensions: {0,0,0}` with no mask. Install Blender, reimport, and drop these two from
      this set to get tunnel data back.
  RampOld
      Not listed in `AAI3Arena.allPrefabs`, so `prefabs.GetList().Find(...)` returns null and
      the spawnable is skipped in silence. It also carries no `Prefab` component, so it would
      throw on `GetComponent<IPrefab>().SetColor(...)` if it were registered. `Ramp` is the
      supported prefab; AAI keeps this one only as legacy geometry.

The ramp abuts the platform without overlapping it: Animal-AI spawns items in
order and refuses a spot already taken, so an overlapping platform would simply
never appear.

Rejection-sample a free spot. Animal-AI retries a *specified* position 20 times
unchanged and then gives up, so an overlapping object simply never spawns; keeping
the boxes apart here is what guarantees the arena contains what it claims to.

### [perception/tracking/tracker.py](perception/tracking/tracker.py)

Image shift per rotate action, as a fraction of width. Calibration: 25.5 px of 256 on the
curriculum captures (~0.145 s/frame). Re-measure if decision period or frame rate changes.

A pickup is evidence about a missing object, never a surviving
detection. Resolve it before emitting this frame's snapshot.

A goal can leave through the bottom just before contact.
Never spend one reward twice if a close miss already terminated.

### [perception/privileged_capture/processor.py](perception/privileged_capture/processor.py)

visible_pixels / amodal_pixels occasionally exceeds 1.0 in the raw capture: a rare mask
colour collision or anti-aliasing edge in Unity's pixel count can inflate visible_pixels
past the true amodal silhouette. The measurement is unreliable past the boundary; clamp
rather than reject the object.

### [skills/tasks.py](skills/tasks.py)

DUA also waits out blackouts here. Animal-AI 4.3.1's `blackouts` never reach the camera
observation (measured: no pixel changes), so these arenas have none.

Arriving is not enough: at full throttle the agent leaves the ramp airborne and flies over
the platform, so success is two readings in a row at rest on it.

DUA's `multi_goal` arena: yellow goals scattered about, here all inside the camera's +-50
degree view at the start (DUA only starts `collect` when it can see one).

DUA only starts interact on a goal it can see, so the goal is always in view at the start;
levels push it to the edge of the view, further away, and smaller.

From the fence on `side` to a little past the line: only the other side is open, so the
policy has to read where the hazard is instead of always swinging the same way.

Each barrier reaches one fence. At both ends in z the path must be
on its open side. Allow half a unit for the agent's radius.
