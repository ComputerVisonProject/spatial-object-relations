"""Run the complete Phase 2 oracle graph pipeline on COCO validation images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .build_graph import build_oracle_graph, validate_oracle_graph
    from .load_coco import DEFAULT_DATA_DIR, CocoValLoader
    from .spatial_rules import SpatialConfig
    from .visualize import visualize_sample
except ImportError:
    from build_graph import build_oracle_graph, validate_oracle_graph
    from load_coco import DEFAULT_DATA_DIR, CocoValLoader
    from spatial_rules import SpatialConfig
    from visualize import visualize_sample

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and visualize oracle scene graphs for 5 COCO images"
    )
    parser.add_argument("--num-images", type=int, default=5)
    parser.add_argument("--min-objects", type=int, default=2)
    parser.add_argument("--max-objects", type=int, default=6)
    parser.add_argument("--require-all-categories", action="store_true")
    parser.add_argument("--left-margin", type=float, default=0.05)
    parser.add_argument("--above-margin", type=float, default=0.05)
    parser.add_argument("--overlap-threshold", type=float, default=0.10)
    parser.add_argument("--overlap-margin", type=float, default=0.02)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = SpatialConfig(
        left_margin=args.left_margin,
        above_margin=args.above_margin,
        overlap_threshold=args.overlap_threshold,
        overlap_margin=args.overlap_margin,
    )

    loader = CocoValLoader(
        annotations_file=args.data_dir / "annotations" / "instances_val2017.json",
        image_dir=args.data_dir / "val2017",
    )
    samples = loader.load_samples(
        max_images=args.num_images,
        min_objects=args.min_objects,
        max_objects=args.max_objects,
        require_all_categories=args.require_all_categories,
    )
    if len(samples) < args.num_images:
        raise RuntimeError(
            f"Requested {args.num_images} images but found only {len(samples)} "
            "matching the selection criteria"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "config": {
            "left_margin": config.left_margin,
            "above_margin": config.above_margin,
            "overlap_threshold": config.overlap_threshold,
            "overlap_margin": config.overlap_margin,
        },
        "images": [],
    }

    for sample in samples:
        graph = build_oracle_graph(sample, config=config)
        validate_oracle_graph(graph, sample, config=config)
        output_path = args.output_dir / f"oracle_{sample.image_id}.png"
        visualize_sample(sample, graph, output_path, config=config)

        relation_counts: dict[str, int] = {"left_of": 0, "above": 0, "overlap": 0}
        edges = []
        for source, target, data in graph.edges(data=True):
            for relation in data["relations"]:
                relation_counts[relation] += 1
            edges.append(
                {
                    "source": source,
                    "target": target,
                    "relation": data["relation"],
                    "relations": data["relations"],
                    "iou": round(float(data.get("iou", 0.0)), 4),
                }
            )
        overlap_pairs = relation_counts["overlap"] // 2
        ambiguities: dict[str, int] = {}
        for item in graph.graph["ambiguous"]:
            ambiguities[item["relation"]] = ambiguities.get(item["relation"], 0) + 1

        entry = {
            "image_id": sample.image_id,
            "file_name": sample.file_name,
            "width": sample.width,
            "height": sample.height,
            "num_objects": len(sample.objects),
            "nodes": [
                {
                    "object_id": obj.object_id,
                    "annotation_id": obj.annotation_id,
                    "category": obj.category_name,
                    "category_id": obj.category_id,
                    "bbox_xywh": list(obj.bbox.xywh),
                }
                for obj in sample.objects
            ],
            "num_directed_edges": graph.number_of_edges(),
            "relation_counts": {
                "left_of": relation_counts["left_of"],
                "above": relation_counts["above"],
                "overlap": overlap_pairs,
            },
            "ambiguous_counts": ambiguities,
            "edges": edges,
            "visualization": str(output_path.relative_to(ROOT)),
        }
        summary["images"].append(entry)

        print(
            f"image {sample.image_id} ({sample.file_name}): "
            f"{len(sample.objects)} nodes, {graph.number_of_edges()} directed edges, "
            f"relations left_of={relation_counts['left_of']} "
            f"above={relation_counts['above']} overlap={overlap_pairs}, "
            f"ambiguous={ambiguities or {}} -> {output_path}"
        )

    summary_path = args.output_dir / "oracle_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
