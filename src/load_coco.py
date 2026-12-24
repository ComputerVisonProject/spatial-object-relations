"""Load COCO 2017 validation annotations for the target object categories.

The loader keeps the project scope deliberately small: it filters the official
COCO annotations to ``person``, ``chair``, and ``dining table`` and returns
plain dataclasses with image metadata and ground-truth bounding boxes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_ANNOTATIONS = DEFAULT_DATA_DIR / "annotations" / "instances_val2017.json"
DEFAULT_IMAGE_DIR = DEFAULT_DATA_DIR / "val2017"

# Official COCO 2017 category ids for the project targets.
TARGET_CATEGORIES: dict[int, str] = {
    1: "person",
    62: "chair",
    67: "dining table",
}


@dataclass(frozen=True)
class BBox:
    """Bounding box in COCO ``xywh`` format plus convenient conversions."""

    xywh: tuple[float, float, float, float]

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        x, y, w, h = self.xywh
        return (x, y, x + w, y + h)

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.xywh
        return (x + w / 2.0, y + h / 2.0)

    @property
    def area(self) -> float:
        _, _, w, h = self.xywh
        return max(w, 0.0) * max(h, 0.0)


@dataclass(frozen=True)
class CocoObject:
    """One filtered ground-truth object annotation."""

    object_id: int
    annotation_id: int
    category_id: int
    category_name: str
    bbox: BBox
    iscrowd: int = 0

    @property
    def center(self) -> tuple[float, float]:
        return self.bbox.center


@dataclass(frozen=True)
class ImageSample:
    """A COCO image and its filtered ground-truth objects."""

    image_id: int
    file_name: str
    width: int
    height: int
    path: Path
    objects: tuple[CocoObject, ...]


class CocoValLoader:
    """Thin wrapper around ``pycocotools`` for the project targets."""

    def __init__(
        self,
        annotations_file: Path | str = DEFAULT_ANNOTATIONS,
        image_dir: Path | str = DEFAULT_IMAGE_DIR,
        category_ids: Sequence[int] | None = None,
    ) -> None:
        self.annotations_file = Path(annotations_file)
        self.image_dir = Path(image_dir)
        if not self.annotations_file.is_file():
            raise FileNotFoundError(
                f"COCO annotation file not found: {self.annotations_file}"
            )
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"COCO image directory not found: {self.image_dir}")

        self.coco = COCO(str(self.annotations_file))
        self.category_ids = tuple(
            category_ids if category_ids is not None else TARGET_CATEGORIES
        )
        self._check_categories()

    def _check_categories(self) -> None:
        coco_cats = {cat["id"]: cat["name"] for cat in self.coco.loadCats(self.coco.getCatIds())}
        for category_id in self.category_ids:
            if category_id not in coco_cats:
                raise ValueError(f"COCO category id {category_id} is missing")
            expected = TARGET_CATEGORIES.get(category_id)
            if expected is not None and coco_cats[category_id] != expected:
                raise ValueError(
                    f"Category id {category_id} is {coco_cats[category_id]!r}, "
                    f"expected {expected!r}"
                )

    def _objects_for_image(self, image_id: int) -> tuple[CocoObject, ...]:
        ann_ids = self.coco.getAnnIds(imgIds=[image_id], catIds=list(self.category_ids))
        annotations = self.coco.loadAnns(ann_ids)
        annotations.sort(key=lambda ann: ann["id"])
        objects: list[CocoObject] = []
        for annotation in annotations:
            # Crowd regions represent groups, not individual objects, and would
            # make the oracle graph nodes/boxes misleading. Keep them out.
            if annotation.get("iscrowd", 0):
                continue
            x, y, w, h = annotation["bbox"]
            objects.append(
                CocoObject(
                    object_id=len(objects),
                    annotation_id=int(annotation["id"]),
                    category_id=int(annotation["category_id"]),
                    category_name=TARGET_CATEGORIES.get(
                        int(annotation["category_id"]),
                        self.coco.loadCats(annotation["category_id"])[0]["name"],
                    ),
                    bbox=BBox((float(x), float(y), float(w), float(h))),
                    iscrowd=int(annotation.get("iscrowd", 0)),
                )
            )
        return tuple(objects)

    def load_samples(
        self,
        max_images: int | None = 5,
        min_objects: int = 2,
        max_objects: int | None = None,
        image_ids: Iterable[int] | None = None,
        require_all_categories: bool = False,
    ) -> list[ImageSample]:
        """Load validation images with filtered ground-truth boxes.

        Parameters
        ----------
        max_images:
            Maximum number of images to return. ``None`` returns all matches.
        min_objects / max_objects:
            Optional bounds on the number of target objects in an image. Using
            ``min_objects >= 2`` avoids empty oracle graphs.
        image_ids:
            Optional explicit list of COCO image ids. When omitted, image ids
            are visited in ascending deterministic order.
        require_all_categories:
            When true, only keep images containing person, chair, and dining
            table (useful for picking rich examples).
        """
        if max_images is not None and max_images < 0:
            raise ValueError("max_images must be non-negative or None")
        if min_objects < 0:
            raise ValueError("min_objects must be non-negative")
        if max_objects is not None and max_objects < min_objects:
            raise ValueError("max_objects must be greater than or equal to min_objects")

        candidate_ids = (
            sorted({int(image_id) for image_id in image_ids})
            if image_ids is not None
            else sorted(int(image_id) for image_id in self.coco.getImgIds())
        )

        samples: list[ImageSample] = []
        for image_id in candidate_ids:
            objects = self._objects_for_image(image_id)
            if len(objects) < max(min_objects, 1):
                continue
            if max_objects is not None and len(objects) > max_objects:
                continue
            if require_all_categories:
                present = {obj.category_id for obj in objects}
                if present != set(self.category_ids):
                    continue

            image_info = self.coco.loadImgs(image_id)[0]
            image_path = self.image_dir / image_info["file_name"]
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image id {image_id} maps to missing file: {image_path}"
                )
            samples.append(
                ImageSample(
                    image_id=image_id,
                    file_name=image_info["file_name"],
                    width=int(image_info["width"]),
                    height=int(image_info["height"]),
                    path=image_path,
                    objects=objects,
                )
            )
            if max_images is not None and len(samples) >= max_images:
                break

        return samples


def load_coco_val(
    max_images: int | None = 5,
    min_objects: int = 2,
    max_objects: int | None = None,
    data_dir: Path | str = DEFAULT_DATA_DIR,
) -> list[ImageSample]:
    """Convenience function to load COCO validation samples."""
    data_dir = Path(data_dir)
    loader = CocoValLoader(
        annotations_file=data_dir / "annotations" / "instances_val2017.json",
        image_dir=data_dir / "val2017",
    )
    return loader.load_samples(
        max_images=max_images,
        min_objects=min_objects,
        max_objects=max_objects,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preview filtered COCO val samples")
    parser.add_argument("--max-images", type=int, default=5)
    parser.add_argument("--min-objects", type=int, default=2)
    parser.add_argument("--max-objects", type=int, default=None)
    args = parser.parse_args()

    for sample in load_coco_val(
        max_images=args.max_images,
        min_objects=args.min_objects,
        max_objects=args.max_objects,
    ):
        counts = {
            name: sum(obj.category_name == name for obj in sample.objects)
            for name in TARGET_CATEGORIES.values()
        }
        print(
            f"image_id={sample.image_id} file={sample.file_name} "
            f"objects={len(sample.objects)} counts={counts}"
        )
