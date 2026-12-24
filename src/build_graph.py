"""Build oracle scene graphs from COCO ground-truth annotations."""

from __future__ import annotations

from itertools import combinations

import networkx as nx

try:
    from .load_coco import ImageSample
    from .spatial_rules import SpatialConfig, evaluate_pair, iou
except ImportError:  # Support running modules directly from src/.
    from load_coco import ImageSample
    from spatial_rules import SpatialConfig, evaluate_pair, iou


def build_oracle_graph(
    sample: ImageSample,
    config: SpatialConfig | None = None,
) -> nx.DiGraph:
    """Construct a directed oracle graph for one COCO image.

    Nodes are integer object ids local to the image. Node attributes include
    ``object_id``, ``annotation_id``, ``category_id``, ``category``,
    ``bbox_xywh``, ``bbox_xyxy``, ``center``, and ``area``. Each directed edge
    has a ``relations`` list and a human-readable ``relation`` label. Symmetric
    overlap is stored as an edge in both directions.
    """
    config = config or SpatialConfig()
    graph = nx.DiGraph()
    graph.graph.update(
        {
            "image_id": sample.image_id,
            "file_name": sample.file_name,
            "width": sample.width,
            "height": sample.height,
            "config": {
                "left_margin": config.left_margin,
                "above_margin": config.above_margin,
                "overlap_threshold": config.overlap_threshold,
                "overlap_margin": config.overlap_margin,
            },
            "ambiguous": [],
        }
    )

    for obj in sample.objects:
        graph.add_node(
            obj.object_id,
            object_id=obj.object_id,
            annotation_id=obj.annotation_id,
            category_id=obj.category_id,
            category=obj.category_name,
            bbox_xywh=list(obj.bbox.xywh),
            bbox_xyxy=list(obj.bbox.xyxy),
            center=list(obj.center),
            area=obj.bbox.area,
        )

    for obj_a, obj_b in combinations(sample.objects, 2):
        result = evaluate_pair(
            obj_a.object_id,
            obj_a.bbox.xyxy,
            obj_b.object_id,
            obj_b.bbox.xyxy,
            sample.width,
            sample.height,
            config=config,
        )
        for source, target, relation in result.edges:
            if graph.has_edge(source, target):
                relations = graph[source][target]["relations"]
                if relation not in relations:
                    relations.append(relation)
                graph[source][target]["relation"] = "+".join(relations)
            else:
                graph.add_edge(
                    source,
                    target,
                    relations=[relation],
                    relation=relation,
                    iou=iou(obj_a.bbox.xyxy, obj_b.bbox.xyxy),
                )
            # Keep iou updated for combined edges as well.
            graph[source][target]["iou"] = result.metrics["iou"]

        for relation, value in result.ambiguous:
            graph.graph["ambiguous"].append(
                {
                    "object_a": obj_a.object_id,
                    "object_b": obj_b.object_id,
                    "relation": relation,
                    "value": float(value),
                }
            )

    return graph


def validate_oracle_graph(
    graph: nx.DiGraph,
    sample: ImageSample,
    config: SpatialConfig | None = None,
) -> None:
    """Assert that graph nodes and edges exactly match COCO + spatial rules."""
    config = config or SpatialConfig()
    assert graph.number_of_nodes() == len(sample.objects), "Node count mismatch"
    assert set(graph.nodes) == {obj.object_id for obj in sample.objects}

    for obj in sample.objects:
        attrs = graph.nodes[obj.object_id]
        assert attrs["annotation_id"] == obj.annotation_id
        assert attrs["category_id"] == obj.category_id
        assert attrs["category"] == obj.category_name
        assert tuple(attrs["bbox_xywh"]) == obj.bbox.xywh
        assert tuple(attrs["bbox_xyxy"]) == obj.bbox.xyxy

    expected_edges: set[tuple[int, int, str]] = set()
    for obj_a, obj_b in combinations(sample.objects, 2):
        expected_edges.update(
            evaluate_pair(
                obj_a.object_id,
                obj_a.bbox.xyxy,
                obj_b.object_id,
                obj_b.bbox.xyxy,
                sample.width,
                sample.height,
                config=config,
            ).edges
        )
    actual_edges = {
        (source, target, relation)
        for source, target, data in graph.edges(data=True)
        for relation in data["relations"]
    }
    assert actual_edges == expected_edges, "Graph edges do not match spatial rules"
