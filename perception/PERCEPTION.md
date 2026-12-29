# Perception

[System overview](../README.md) · [Next stage — Decision](../decision/DECISION.md)

A policy needs to know whether a goal is visible, whether a wall hides it, and whether it is the same goal as before. One camera image can support the first judgment. The other two depend on geometry and history. PDEF keeps these sources of evidence separate.

```mermaid
flowchart TD
    A[RGB frame and agent sensors] --> B[YOLO segmentation]
    B --> C[Grouped detections]
    C --> D[Track association and memory]
    A --> D
    E[Pickup reward] --> D
    D --> F[Graph nodes and relations]
    F --> G[Decision atoms]
    F --> H[Skill slots]
    I[Offline annotations] -. training and scoring only .-> J[Detector checkpoint]
    J --> B
```

## 1. Build and test the detector

| Entry point | Data flow and checks |
|---|---|
| [Capture](../notebooks/01_process_captures.ipynb) | [Curriculum](curriculum.py) generates scenarios. [Processing](privileged_capture/processor.py) aligns RGB, instance IDs and annotations. Oracle graphs belong to offline evaluation. |
| [Dataset](../notebooks/02_build_yolo26_dataset.ipynb) | [Conversion](dataset/converter.py) and [export](dataset/export.py) produce labels. Keep correlated frames in the same split. Run [validation](dataset/validation.py) after [merging](dataset/merge.py). Inspect [class samples](dataset/class_samples.py) for missing classes and broken polygons. |
| [Augmentation](../notebooks/03_augment_dataset.ipynb) | [Transforms](dataset/augment.py) change training images and labels together. Hold out the original validation and test groups. |
| [Detector](../notebooks/04_train_yolo26_detector.ipynb) | Use [evaluation](detection/evaluation.py) on existing weights. [Training](detection/training.py) is opt-in. Changing class order changes the meaning of the checkpoint. |

Runtime imports must never depend on the annotation codecs, curriculum or dataset. Agent position can be present in a frame for evaluation. Neither policy takes simulator coordinates as an input. The detector sees pixels, the tracker can consume the agent's motion and reward, and the graph exposes beliefs.

## 2. Read a frame and detect objects

[Sources](sources.py) produce [Frame and Agent](types.py) records. An image is an RGB uint8 array with shape `(height, width, 3)`. Box coordinates are pixel edges `(x0, y0, x1, y1)` with the origin at top left. In the skill environment a sample spans three physics ticks, $3 \times 0.02 = 0.06$ simulated seconds. Changing the viewer size leaves this clock and the 256 × 256 camera unchanged.

[YoloDetector.detect_batch](yolo.py) validates each frame, reverses RGB to BGR once and requests full-resolution masks. The default confidence threshold is 0.25. Exact duplicate box coordinates share a candidate. Each class keeps its largest score. Given those scores $s_c$,

$$
p_c=\frac{s_c}{\max(1,\sum_k s_k)},\qquad u=\max(0,1-\sum_c p_c).
$$

For scores 0.60 and 0.15 the unknown mass is 0.25. The detection confidence is the largest original score. After clipping boxes and discarding degenerate ones, the most confident candidate owns each overlapping pixel. A fully covered object can retain a box with `mask=None`. A detector ID is local to one frame.

## 3. Track identity through missed frames

[Tracker.update](tracking/tracker.py) predicts image motion, then assigns at most one detection to each track. The [calibration](../configs/tracker.json) controls all gates and decay rates.

1. Rank eligible pairs by $S=\operatorname{IoU}(B_{\rm pred},B_{\rm det})(0.5+0.5s)$ where $s$ is class similarity. Default minimum IoU is 0.1. Require similarity at least 0.2 unless IoU reaches 0.7.
2. For unmatched detections, compare distance to the last and predicted centres. Reject excessive scale changes. Within distance gate $g$, rank by $s(1-d/g)$ using normalized distance $d$. Both passes assign greedily.
3. On a hit, combine labels using $w=\min(n,10)$ prior observations. For each class, $p'=(wp+p_{\rm det})/(w+1)$. Existence increases as $e'=e+(1-e)0.5c$, with detection confidence $c$. A track at 0.5 with a 0.9 hit reaches 0.725.

| Visibility | Interpretation | Default existence multiplier on a miss |
|---|---|---|
| `visible` or `partially_visible` | Associated object | Hit update |
| `unobservable` | Camera cannot provide evidence | 1.0 |
| `out_of_view` | Predicted outside or leaving the frame | 0.995 |
| `occluded` | A nearer object covers it | 0.98 |
| `lost` | Unexplained miss | 0.85 |
| `terminated` | Retired identity, for example after collection | No longer a candidate |

For each miss $e'=d_{\rm state}e$. The tracker also checks miss counts, existence and evidence of disappearance near the agent. A positive pickup can retire a missing goal before the next choice. A still-detected goal keeps its ID. In arenas with other sources of positive reward, revisit `pickup_classes` before using that inference.

## 4. Build nodes and relations

[SceneGraphBuilder.update](scene_graph.py) creates a snapshot. The [ontology](../configs/ontology.json) maps each semantic class $c$ to a fraction $f_{ct}$ of simulator mappings with function $t$. Set $L_t=\sum_c p_c f_{ct}$. When enough class mass is known, the function estimate is $L_t/(1-u)$, bounded above by one. Its uncertainty interval is $[L_t,\min(1,L_t+u)]$. With too little evidence, the point estimate can be `None`.

[Relation inference](relations.py) uses the [camera and relation settings](../configs/scene_graph.json). For focal length $f$, camera height $h$, principal point $(c_x,c_y)$ and bottom centre $(x_b,y_b)$, floor contact gives

$$
Z=\frac{hf}{y_b-c_y},\qquad X=\frac{(x_b-c_x)Z}{f}.
$$

Depth is unavailable for a cut-off bottom or a contact too close to the horizon. Elevated objects can violate the floor assumption. Treat a missing relation as unknown. Fresh evidence, remembered edges and age limits are tracked separately.

For a goal candidate, $q=P(\mathrm{collectable})(1-P(\mathrm{harmful}))e$. A nearer visible box crossing the widened line from the bottom centre to the goal can generate `danger_between` or `path_blocked_by`. Its score multiplies the configured weight by $q$, the obstacle's existence and its functional belief. For side choice, `_p_more` accumulates a distribution over the count difference $D=N_L-N_R$. Each candidate either contributes its side's signed unit with probability $q$ or zero. `more_goals_left` uses $P(D>0)$ and ties contribute to neither side.

## 5. Replay and debug

```python
from perception.ontology import load_ontology
from perception.scene_graph import SceneGraphBuilder, SceneGraphConfig
from perception.sources import prerecorded_frames
from perception.tracking import Tracker, TrackerConfig
from perception.yolo import YoloDetector

ontology = load_ontology("configs/ontology.json")
detector = YoloDetector("runs/detector/notebook_yolo26n_seg/weights/best.pt")
tracker = Tracker(TrackerConfig.from_json_file("configs/tracker.json"), ontology)
builder = SceneGraphBuilder(SceneGraphConfig.from_json_file("configs/scene_graph.json"), ontology)

for frame in prerecorded_frames("captures/curriculum_run/rgb/curriculum-0108"):
    detections = detector.detect(frame.image)
    tracks = tracker.update(frame, detections)
    graph = builder.update(frame, tracks)
    print(graph.index, [(n.id, n.visibility, round(n.existence, 2)) for n in graph.nodes])
    break
```

Remove the break for temporal analysis. Keep the same tracker and builder throughout an episode. Frame indexes and timestamps must increase. Changing the episode ID resets memory. Use [runtime I/O](io.py) for version 2 snapshots and mask PNGs, with fresh output paths. `builder.history(macro_only=True)` reads the retained macro snapshots.

When a skill turns toward the wrong object, inspect [detections](../notebooks/05_runtime_inference.ipynb) first, then [track IDs](../notebooks/06_tracking.ipynb) and finally [relation evidence](../notebooks/07_scene_graphs.ipynb). A correct box with a new ID can trigger a new hazard interruption. Verify model bytes and fixed images with [inference tests](../tests/unit/test_inference.py), identity with [tracking tests](../tests/unit/test_tracking.py) and history with [graph tests](../tests/unit/test_scene_graph.py).
