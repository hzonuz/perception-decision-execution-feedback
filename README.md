# Perception–Decision–Execution–Feedback

Animal-AI perception in three steps: **detect → track and remember → build a scene graph**.

**Start at notebook 05 to use the trained model.** The existing YOLO26 segmentation checkpoint is at
`runs/detector/notebook_yolo26n_seg/weights/best.pt`. Training is optional and disabled by default
in notebook 04. Refactoring Python does not change the trained network, weights, class ordering,
RGB preprocessing, or mask conversion.

```mermaid
flowchart LR
    RGB[Recorded RGB or live observations] --> YOLO[YoloDetector]
    YOLO --> Tracks[Tracker: identity and memory]
    Tracks --> Graph[SceneGraphBuilder: relations and history]
    Graph --> Inspect[Inspect, save, or pass to a future policy]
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

## Seven notebooks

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

## Where to extend it

| Area | Code |
|---|---|
| Learned segmentation | `perception/yolo.py` — model loading and prediction conversion |
| Observation inputs | `perception/sources.py` — recorded images or live Animal-AI sensors |
| Identity and memory | `perception/tracking/` — association, decay, termination; offline identity metrics |
| Relations and graph history | `perception/relations.py`, `perception/scene_graph.py` |
| Files and image overlays | `perception/io.py`, `perception/visualize.py` |
| Offline preparation | `perception/privileged_capture/`, `perception/dataset/`, `perception/curriculum.py` |
| Detector evaluation | `perception/detection/` — dataset checks, settings, and reusable sliced metrics |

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
artifacts are absent; tests never download weights or train a model.
