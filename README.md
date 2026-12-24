# Spatial Object Relations

Computer-vision project on spatial object relations using the official COCO 2017
dataset. This repository contains the reproducible environment setup, dataset
acquisition helpers, and verification pipeline for the target categories
`person` (id 1), `chair` (id 62), and `dining table` (id 67 in the official
COCO 2017 annotations).

## 1. Python version

The project was developed with **Python 3.14.10** on Linux (x86-64). The project
uses a local virtual environment and never installs packages globally.

```bash
python3 --version
```

## 2. Virtual environment

Create and activate the environment from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows (PowerShell) activation is `.venv\Scripts\Activate.ps1`.

## 3. Dependency installation

All dependencies are listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

For a CPU-only machine, install the official CPU PyTorch wheels first to avoid
downloading unnecessary CUDA libraries:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
```

Verify that PyTorch, torchvision, CUDA availability, and `pycocotools` work:

```bash
python scripts/check_env.py
```

## 4. Dataset download

The project uses the official COCO 2017 dataset:
<https://cocodataset.org/#download>.

```bash
mkdir -p data
cd data

wget http://images.cocodataset.org/zips/val2017.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip

unzip val2017.zip
unzip annotations_trainval2017.zip
```

For fine-tuning, additionally download the training images (~18 GB):

```bash
cd data
wget http://images.cocodataset.org/zips/train2017.zip
unzip train2017.zip
```

The download and extraction commands are idempotent: existing valid archives are
not downloaded again. Dataset files, archives, model weights, and generated
outputs are excluded from Git by `.gitignore`.

## 5. Dataset directory structure

```text
data/
├── train2017/                 # optional until fine-tuning (118k images)
├── val2017/                   # 5k validation images
└── annotations/
    ├── instances_train2017.json
    └── instances_val2017.json
```

## 6. Pipeline commands

Run every command from the repository root with `.venv` active.

Verify the environment:

```bash
python scripts/check_env.py
```

Verify the COCO validation dataset and render ground-truth boxes for five
validation images containing the target categories:

```bash
python scripts/verify_dataset.py
```

The script checks:

- `data/val2017` and `data/annotations/instances_val2017.json` exist;
- `instances_val2017.json` loads through `pycocotools`;
- target categories exist with the expected ids (`person=1`, `chair=62`,
  `dining table=67`);
- five validation images with target annotations exist on disk and their
  dimensions match COCO metadata;
- a labeled visualization is saved to `results/dataset_verification.png`.

### Phase 2: oracle scene graphs

Build, validate, and visualize oracle graphs for five COCO validation images:

```bash
.venv/bin/python -m src.run_oracle_pipeline \
  --num-images 5 \
  --min-objects 2 \
  --max-objects 6
```

The command selects five validation images with 2–6 target-category objects
(`person`, `chair`, `dining table`), skips `iscrowd=1` annotations, and writes
one two-panel figure per image to `results/oracle_<image_id>.png` plus
`results/oracle_summary.json`. Use `--require-all-categories` to require all
three target categories in every selected image. All four spatial thresholds
can be overridden with `--left-margin`, `--above-margin`,
`--overlap-threshold`, and `--overlap-margin`.

The Phase 2 modules are:

- `src/load_coco.py`: filtered COCO validation loader and box/image dataclasses.
- `src/spatial_rules.py`: center/IoU geometry and spatial-relation rules.
- `src/build_graph.py`: oracle directed-graph construction and validation.
- `src/visualize.py`: ground-truth boxes and oracle-graph rendering.
- `src/run_oracle_pipeline.py`: five-image execution and JSON summary writer.

Each graph is an `nx.DiGraph`: nodes are local object ids (`0..N-1`) carrying
the COCO `annotation_id`, category, and bounding box; directed edges carry the
relationship label, the list of relations on that edge, and pairwise IoU.
Ambiguous pairs are recorded under `graph.graph["ambiguous"]` and no edge is
created.

#### Spatial rule definitions

For a box `(x1, y1, x2, y2)` in pixel coordinates, the center is
`((x1 + x2) / 2, (y1 + y2) / 2)` and the image origin is top-left (so `y`
grows downward). With image size `(W, H)` and defaults
`left_margin=0.05`, `above_margin=0.05`, `overlap_threshold=0.10`, and
`overlap_margin=0.02`:

- `left_of(A, B)` (`A -> B`): holds when
  `cx_B - cx_A > left_margin * W`; ambiguous when
  `|cx_B - cx_A| <= left_margin * W`.
- `above(A, B)` (`A -> B`): holds when
  `cy_B - cy_A > above_margin * H`; ambiguous when
  `|cy_B - cy_A| <= above_margin * H`.
- `overlap(A, B)` (symmetric): using
  `IoU = area(A ∩ B) / area(A ∪ B)`, holds when
  `IoU >= overlap_threshold + overlap_margin`, is ambiguous in
  `[overlap_threshold - overlap_margin, overlap_threshold + overlap_margin)`
  when the margin is positive, and is stored as edges in both directions when
  true. With a zero margin it holds when `IoU >= overlap_threshold`.

## Repository layout

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── scripts
│   ├── check_env.py        # PyTorch / torchvision / CUDA / pycocotools check
│   └── verify_dataset.py   # COCO 2017 verification and visualization
└── src
    ├── __init__.py
    ├── load_coco.py          # COCO validation loader
    ├── spatial_rules.py      # Spatial relation math and rules
    ├── build_graph.py        # Oracle graph construction/validation
    ├── visualize.py          # Oracle graph visualization
    └── run_oracle_pipeline.py # Phase 2 five-image runner
```

## Notes

- Never commit `data/`, `.venv/`, model weights (`*.pth`, `*.pt`, `*.ckpt`),
  or generated `results/`.
- `prompt.md` is local project configuration and is intentionally ignored.
