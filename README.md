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

## Repository layout

```text
.
├── .gitignore
├── README.md
├── requirements.txt
└── scripts
    ├── check_env.py        # PyTorch / torchvision / CUDA / pycocotools check
    └── verify_dataset.py   # COCO 2017 verification and visualization
```

## Notes

- Never commit `data/`, `.venv/`, model weights (`*.pth`, `*.pt`, `*.ckpt`),
  or generated `results/`.
- `prompt.md` is local project configuration and is intentionally ignored.
