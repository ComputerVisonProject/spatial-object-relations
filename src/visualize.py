"""Visualize COCO ground-truth boxes and their oracle scene graph."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import networkx as nx
from PIL import Image

try:
    from .load_coco import ImageSample
except ImportError:
    from load_coco import ImageSample

CATEGORY_COLORS = {
    "person": "#e6194b",
    "chair": "#3cb44b",
    "dining table": "#4363d8",
}


def _truncate(text: str, limit: int = 40) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def visualize_sample(
    sample: ImageSample,
    graph: nx.DiGraph,
    output_path: Path | str,
    config=None,
) -> Path:
    """Save a two-panel figure: GT boxes (left) and oracle graph (right)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image = Image.open(sample.path).convert("RGB")
    fig, (ax_img, ax_graph) = plt.subplots(1, 2, figsize=(16, 7.5))

    # --- Left: original image with ground-truth bounding boxes ---
    ax_img.imshow(image)
    ax_img.set_title(
        f"Ground truth — image {sample.image_id} ({sample.file_name})",
        fontsize=11,
    )
    ax_img.axis("off")
    for obj in sample.objects:
        x1, y1, x2, y2 = obj.bbox.xyxy
        color = CATEGORY_COLORS.get(obj.category_name, "#800000")
        ax_img.add_patch(
            patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor=color,
                linewidth=2,
            )
        )
        label = f"#{obj.object_id} {obj.category_name}"
        ax_img.text(
            x1,
            max(y1 - 3, 0),
            label,
            color="white",
            fontsize=8,
            va="bottom",
            bbox={"facecolor": color, "edgecolor": "none", "pad": 1.5},
        )

    # --- Right: oracle graph laid out at the objects' image centers ---
    ax_graph.set_title(
        f"Oracle graph — {graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} directed edges",
        fontsize=11,
    )
    # Place nodes at bbox centers in image coordinates, with y flipped so the
    # graph layout mirrors the image orientation (top of image at top).
    pos = {}
    node_colors = []
    node_labels = {}
    for node, attrs in graph.nodes(data=True):
        cx, cy = attrs["center"]
        pos[node] = (cx, sample.height - cy)
        node_colors.append(CATEGORY_COLORS.get(attrs["category"], "#800000"))
        node_labels[node] = f"#{node}\n{attrs['category']}"

    # Seat node positions gently apart to keep labels legible when centers
    # are close. This is display-only and does not alter graph semantics.
    if len(pos) > 1:
        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        x_span = max(max(xs) - min(xs), sample.width * 0.1)
        y_span = max(max(ys) - min(ys), sample.height * 0.1)
        scale_x = sample.width / x_span
        scale_y = (sample.height * 0.85) / y_span
        for node, (x, y) in pos.items():
            # Normalize around the mean so nodes fill the panel.
            pos[node] = (
                (x - sum(xs) / len(xs)) * min(scale_x, 2.0),
                (y - sum(ys) / len(ys)) * min(scale_y, 2.0),
            )

    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax_graph,
        node_color=node_colors,
        node_size=1600,
        edgecolors="black",
        linewidths=1.2,
    )
    nx.draw_networkx_labels(
        graph,
        pos,
        labels=node_labels,
        ax=ax_graph,
        font_size=7,
        font_color="white",
        font_weight="bold",
    )

    # Draw one display element per unordered pair. Symmetric overlap is drawn
    # once as a dashed segment; left_of/above are curved arrows. Opposite
    # directional relations use opposite-looking arcs and offset labels.
    def relation_color(relations: list[str]) -> str:
        if relations == ["left_of"]:
            return "#1f77b4"
        if relations == ["above"]:
            return "#d97706"
        return "#555555"

    def directional_relations(edge_data: dict | None) -> list[str]:
        if not edge_data:
            return []
        return [
            relation
            for relation in ("left_of", "above")
            if relation in edge_data.get("relations", [])
        ]

    def draw_directed_arrow(
        source: int,
        target: int,
        relations: list[str],
        curve: float,
    ) -> None:
        color = relation_color(relations)
        ax_graph.annotate(
            "",
            xy=pos[target],
            xytext=pos[source],
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "linewidth": 1.6,
                "shrinkA": 26,
                "shrinkB": 26,
                "connectionstyle": f"arc3,rad={curve}",
                "alpha": 0.85,
            },
        )
        # Midpoint of the quadratic Bezier used by Matplotlib's arc3.
        dx = pos[target][0] - pos[source][0]
        dy = pos[target][1] - pos[source][1]
        mid_x = (pos[source][0] + pos[target][0]) / 2.0 + 0.5 * curve * dy
        mid_y = (pos[source][1] + pos[target][1]) / 2.0 - 0.5 * curve * dx
        ax_graph.text(
            mid_x,
            mid_y,
            _truncate("+".join(relations), 28),
            fontsize=6.5,
            ha="center",
            va="center",
            color=color,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
                "pad": 0.5,
            },
            zorder=5,
        )

    nodes = list(graph.nodes)
    for index, source in enumerate(nodes):
        for target in nodes[index + 1 :]:
            forward = graph.get_edge_data(source, target)
            reverse = graph.get_edge_data(target, source)
            forward_relations = directional_relations(forward)
            reverse_relations = directional_relations(reverse)
            forward_overlap = bool(forward and "overlap" in forward["relations"])
            reverse_overlap = bool(reverse and "overlap" in reverse["relations"])
            has_overlap = forward_overlap or reverse_overlap

            if not (forward_relations or reverse_relations or has_overlap):
                continue

            p1, p2 = pos[source], pos[target]

            if has_overlap:
                ax_graph.annotate(
                    "",
                    xy=p2,
                    xytext=p1,
                    arrowprops={
                        "arrowstyle": "-",
                        "color": "#7b2cbf",
                        "linewidth": 1.8,
                        "linestyle": "--",
                        "shrinkA": 26,
                        "shrinkB": 26,
                        "alpha": 0.85,
                    },
                )
                ax_graph.text(
                    (p1[0] + p2[0]) / 2.0,
                    (p1[1] + p2[1]) / 2.0,
                    "overlap",
                    fontsize=6.5,
                    ha="center",
                    va="center",
                    color="#7b2cbf",
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.82,
                        "pad": 0.5,
                    },
                    zorder=5,
                )

            # When both directions carry relations, using the same rad on each
            # directed annotation bends the two arcs onto opposite sides.
            curve = 0.14 if (forward_relations and reverse_relations) else 0.12
            if forward_relations:
                draw_directed_arrow(source, target, forward_relations, curve)
            if reverse_relations:
                draw_directed_arrow(target, source, reverse_relations, curve)

    handles = [
        Line2D([0], [0], marker="o", color="w", label=name,
               markerfacecolor=color, markersize=8)
        for name, color in CATEGORY_COLORS.items()
    ]
    handles.extend(
        [
            Line2D([0], [0], color="#1f77b4", lw=1.6, label="left_of"),
            Line2D([0], [0], color="#d97706", lw=1.6, label="above"),
            Line2D([0], [0], color="#7b2cbf", lw=1.8, ls="--", label="overlap"),
        ]
    )
    ax_graph.legend(handles=handles, loc="lower left", fontsize=8, frameon=True)

    # Keep graph centered with padding; image coordinate y already flipped.
    if pos:
        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        margin_x = max((max(xs) - min(xs)) * 0.35, 1.0)
        margin_y = max((max(ys) - min(ys)) * 0.35, 1.0)
        ax_graph.set_xlim(min(xs) - margin_x, max(xs) + margin_x)
        ax_graph.set_ylim(min(ys) - margin_y, max(ys) + margin_y)
    ax_graph.set_aspect("equal", adjustable="box")
    ax_graph.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path
