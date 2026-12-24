"""Verify the COCO 2017 validation dataset and visualize ground-truth boxes."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ANN_FILE = DATA_DIR / "annotations" / "instances_val2017.json"
VAL_DIR = DATA_DIR / "val2017"
OUT_DIR = ROOT / "results"

# Official COCO 2017 category ids.
# Note: "dining table" is id 67 in instances_val2017.json (not 68).
TARGET_CATEGORIES = {
    "person": 1,
    "chair": 62,
    "dining table": 67,
}
CATEGORY_COLORS = {
    1: "#e6194b",
    62: "#3cb44b",
    67: "#4363d8",
}


def main() -> None:
    if not VAL_DIR.is_dir():
        raise FileNotFoundError(f"Missing validation image directory: {VAL_DIR}")
    if not ANN_FILE.is_file():
        raise FileNotFoundError(f"Missing annotation file: {ANN_FILE}")

    coco = COCO(str(ANN_FILE))

    cats = coco.loadCats(coco.getCatIds())
    by_name = {c["name"]: c["id"] for c in cats}
    for name, expected_id in TARGET_CATEGORIES.items():
        assert name in by_name, f"Category '{name}' is missing"
        assert by_name[name] == expected_id, (
            f"Category '{name}' has id {by_name[name]}, expected {expected_id}"
        )
        print(f"Category OK: {name} (id={by_name[name]})")

    target_ids = set(TARGET_CATEGORIES.values())
    img_ids = set()
    for cat_id in target_ids:
        img_ids.update(coco.getImgIds(catIds=[cat_id]))

    selected = []
    for img_id in sorted(img_ids):
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[img_id], catIds=list(target_ids)))
        present = {a["category_id"] for a in anns}
        if len(present) >= 2:
            selected.append(img_id)
        if len(selected) == 5:
            break
    if len(selected) < 5:
        selected = sorted(img_ids)[:5]
    assert len(selected) == 5, "Could not find 5 validation images with target categories"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    for ax, img_id in zip(axes, selected):
        info = coco.loadImgs(img_id)[0]
        img_path = VAL_DIR / info["file_name"]
        assert img_path.is_file(), f"Missing image file for id {img_id}: {img_path}"
        image = Image.open(img_path).convert("RGB")
        assert image.size == (info["width"], info["height"]), (
            f"Dimension mismatch for {img_path}: {image.size} vs "
            f"({info['width']}, {info['height']})"
        )
        ax.imshow(image)
        ax.set_title(f"id={img_id} {info['file_name']}", fontsize=8)
        ax.axis("off")

        anns = coco.loadAnns(coco.getAnnIds(imgIds=[img_id], catIds=list(target_ids)))
        for ann in anns:
            x, y, w, h = ann["bbox"]
            color = CATEGORY_COLORS.get(ann["category_id"], "yellow")
            ax.add_patch(
                patches.Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=2)
            )
            label = coco.loadCats(ann["category_id"])[0]["name"]
            ax.text(
                x,
                max(y - 2, 0),
                label,
                color="white",
                fontsize=7,
                bbox={"facecolor": color, "edgecolor": "none", "pad": 1},
            )
        print(
            f"Image OK: id={img_id} file={info['file_name']} "
            f"size={image.size} target_annotations={len(anns)}"
        )

    fig.tight_layout()
    out_path = OUT_DIR / "dataset_verification.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved visualization to {out_path}")


if __name__ == "__main__":
    main()
