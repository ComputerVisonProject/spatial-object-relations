"""Spatial relationship rules for oracle scene graphs.

Mathematical definitions
------------------------
Let a bounding box be ``B = (x1, y1, x2, y2)`` in pixel coordinates with the
origin at the top-left corner (so ``y`` grows downwards). Its width, height,
and center are::

    w = x2 - x1
    h = y2 - y1
    c = ((x1 + x2) / 2, (y1 + y2) / 2) = (cx, cy)

For two boxes ``A`` and ``B`` and an image of size ``(W, H)``:

``left_of(A, B)`` (directed A -> B)
    Let ``dx = cx_B - cx_A`` and margin ``m_x = left_margin * W``.
    - Holds when ``dx > m_x`` (A's center is clearly to the left of B's).
    - Fails when ``dx < -m_x`` (B is to the left of A).
    - Ambiguous when ``|dx| <= m_x``: the centers are too close to call and
      no relationship edge is added.

``above(A, B)`` (directed A -> B)
    Let ``dy = cy_B - cy_A`` and margin ``m_y = above_margin * H``.
    Because image ``y`` grows downwards, A is above B when ``cy_A < cy_B``.
    - Holds when ``dy > m_y``.
    - Fails when ``dy < -m_y`` (B is above A).
    - Ambiguous when ``|dy| <= m_y``: no edge is added.

``overlap(A, B)`` (symmetric)
    Let ``I = area(A intersect B)`` and ``U = area(A union B) = area(A) +
    area(B) - I``. The intersection-over-union is ``IoU = I / U``.
    With threshold ``t = overlap_threshold`` and margin ``m``:
    - Holds (symmetrically) when ``IoU >= t + m``.
    - Ambiguous when ``t - m <= IoU < t + m`` (for ``m > 0``): no edge is
      forced.
    - Fails otherwise (``IoU < t - m`` for ``m > 0``).
    When ``m == 0``, overlap holds iff ``IoU >= t``.

All margins are configurable fractions of the image width/height or a unitless
IoU margin, so the same rules scale to any image resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

BBoxTuple = tuple[float, float, float, float]


@dataclass(frozen=True)
class SpatialConfig:
    """Configurable margins for the spatial rules."""

    left_margin: float = 0.05  # fraction of image width
    above_margin: float = 0.05  # fraction of image height
    overlap_threshold: float = 0.10  # minimum IoU to call overlap
    overlap_margin: float = 0.02  # ambiguity band around overlap_threshold


def center(box: BBoxTuple) -> tuple[float, float]:
    """Return the bounding-box center from ``(x1, y1, x2, y2)``."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def intersection_area(box_a: BBoxTuple, box_b: BBoxTuple) -> float:
    """Area of intersection of two ``(x1, y1, x2, y2)`` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    return inter_w * inter_h


def union_area(box_a: BBoxTuple, box_b: BBoxTuple) -> float:
    """Area of union of two ``(x1, y1, x2, y2)`` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return area_a + area_b - intersection_area(box_a, box_b)


def iou(box_a: BBoxTuple, box_b: BBoxTuple) -> float:
    """Intersection-over-union for two boxes."""
    union = union_area(box_a, box_b)
    if union <= 0.0:
        return 0.0
    return intersection_area(box_a, box_b) / union


def left_of(
    box_a: BBoxTuple,
    box_b: BBoxTuple,
    image_width: float,
    margin_fraction: float = 0.05,
) -> Optional[bool]:
    """Return True if A is left of B, False if not, None if ambiguous."""
    if margin_fraction < 0:
        raise ValueError("margin_fraction must be non-negative")
    cx_a, _ = center(box_a)
    cx_b, _ = center(box_b)
    margin = margin_fraction * image_width
    delta = cx_b - cx_a
    if abs(delta) <= margin:
        return None
    return delta > 0


def above(
    box_a: BBoxTuple,
    box_b: BBoxTuple,
    image_height: float,
    margin_fraction: float = 0.05,
) -> Optional[bool]:
    """Return True if A is above B, False if not, None if ambiguous."""
    if margin_fraction < 0:
        raise ValueError("margin_fraction must be non-negative")
    _, cy_a = center(box_a)
    _, cy_b = center(box_b)
    margin = margin_fraction * image_height
    delta = cy_b - cy_a
    if abs(delta) <= margin:
        return None
    return delta > 0


def overlap(
    box_a: BBoxTuple,
    box_b: BBoxTuple,
    threshold: float = 0.10,
    margin: float = 0.02,
) -> Optional[bool]:
    """Return True if boxes overlap, False if not, None if ambiguous."""
    if threshold < 0 or margin < 0:
        raise ValueError("threshold and margin must be non-negative")
    value = iou(box_a, box_b)
    upper = threshold + margin
    lower = threshold - margin
    if margin == 0:
        return value >= upper
    if value >= upper:
        return True
    if value >= lower:
        return None
    return False


@dataclass(frozen=True)
class PairRelations:
    """Decisions for one unordered pair of objects.

    ``edges`` contains ``(source_id, target_id, relation)`` tuples that hold.
    ``ambiguous`` contains ``(relation, value)`` entries that were suppressed
    rather than forced into an edge.
    """

    edges: tuple[tuple[int, int, str], ...]
    ambiguous: tuple[tuple[str, float], ...]
    metrics: dict[str, float]


def evaluate_pair(
    object_id_a: int,
    box_a: BBoxTuple,
    object_id_b: int,
    box_b: BBoxTuple,
    image_width: float,
    image_height: float,
    config: SpatialConfig | None = None,
) -> PairRelations:
    """Evaluate left-of, above, and overlap for an unordered object pair."""
    config = config or SpatialConfig()
    edges: list[tuple[int, int, str]] = []
    ambiguous: list[tuple[str, float]] = []

    cx_a, cy_a = center(box_a)
    cx_b, cy_b = center(box_b)
    dx = cx_b - cx_a
    dy = cy_b - cy_a
    overlap_iou = iou(box_a, box_b)

    left_decision = left_of(
        box_a, box_b, image_width, margin_fraction=config.left_margin
    )
    if left_decision is True:
        edges.append((object_id_a, object_id_b, "left_of"))
    elif left_decision is False:
        edges.append((object_id_b, object_id_a, "left_of"))
    else:
        ambiguous.append(("left_of", dx))

    above_decision = above(
        box_a, box_b, image_height, margin_fraction=config.above_margin
    )
    if above_decision is True:
        edges.append((object_id_a, object_id_b, "above"))
    elif above_decision is False:
        edges.append((object_id_b, object_id_a, "above"))
    else:
        ambiguous.append(("above", dy))

    overlap_decision = overlap(
        box_a,
        box_b,
        threshold=config.overlap_threshold,
        margin=config.overlap_margin,
    )
    if overlap_decision is True:
        # Overlap is symmetric; store it as a directed edge in both directions.
        edges.append((object_id_a, object_id_b, "overlap"))
        edges.append((object_id_b, object_id_a, "overlap"))
    elif overlap_decision is None:
        ambiguous.append(("overlap", overlap_iou))

    metrics = {"dx": dx, "dy": dy, "iou": overlap_iou}
    return PairRelations(edges=tuple(edges), ambiguous=tuple(ambiguous), metrics=metrics)
