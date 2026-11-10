# Working on this project

Read README.md for architecture, notebook order, and data conventions. The runtime has three
stages: `YoloDetector.detect(image)` → `Tracker.update(frame, detections)` →
`SceneGraphBuilder.update(frame, tracks)`. The seven flat runtime records live in
`perception/types.py`; boxes/vectors are tuples, scores/functions are dictionaries.

Use the existing `venv/bin/python` (Python 3.14.4). `pyproject.toml` is the only dependency manifest.
Do not upgrade Python, Unity, Animal-AI, Torch, or Ultralytics as part of a refactor. The compatibility
baseline is `configs/compatibility.json`. Do not install the unrelated `mlagents` trainer.

The trained YOLO26 model is already usable. Preserve all checkpoint bytes, network architecture,
class ordering, RGB→BGR preprocessing, grouping, and mask ownership. Notebook 04 defaults to
`TRAIN=False`; evaluate existing weights and write reports to a new folder. Never retrain or
replace weights unless explicitly asked. Runtime output writers refuse existing destinations.

Notebooks own experiment orchestration, one-off plots, timing experiments, and report formatting.
Keep reusable algorithms, metrics, validation, and image overlays in Python. Explain each notebook
step and show intermediate data. Keep seven focused notebooks. Start at 05 for existing weights.
Do not reintroduce a generic pipeline runner, callback API, detector inheritance framework,
ASP export, or speculative transformer/learned-relation plugin types.

The privileged boundary matters: Unity annotations and oracle graphs are only for offline capture,
dataset preparation, debugging, and evaluation. Capture records/explicit codecs live under
`perception.privileged_capture`. Runtime sources, YOLO, tracking, graphs, and runtime I/O must never
import it or `perception.dataset`. Offline code may import the runtime. `ontology.py` itself is
independent of capture processing. Exact simulator object state never feeds predicted inference.

Keep all dataset capabilities: curriculum generation, capture processing, YOLO/COCO export,
grouped splits, leakage checks, merging, augmentation, statistics, class samples, contact sheets.
Preserve existing capture/annotation/oracle/ontology/dataset formats. Runtime JSON is version 2;
there are intentionally no compatibility wrappers for deleted Python APIs or old runtime JSON.

Unknown is not false: preserve `None`, unknown class mass, and omitted relations. IDs/history reset
on episode changes, timestamps and frame indexes increase within episodes, and snapshot data must
not change after later updates. Keep calibrated camera and action-motion settings unchanged.

Run `PYTHONPATH=. venv/bin/python -m unittest discover -s tests`. Retain behavioral assertions
when migrating tests. Notebook checks include parsing and bounded top-to-bottom execution using
temporary outputs, with training disabled. Validate model bytes and fixed-input predictions with
`tests/fixtures/yolo_regression.json`; do not add weights or large recordings to git.

Update README and the owning notebook whenever behavior changes. No separate documentation tree
or duplicate dependency manifest is needed. Keep the code direct and avoid unused abstractions.
