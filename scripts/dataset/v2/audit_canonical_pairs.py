"""Read-only quality audit for the selected canonical raw/GT pairs."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys as _layout_sys
_layout_sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.dataset.layout import DATA_ROOT, PROJECT_ROOT, WORKSPACE_ROOT, resolve_source
import csv
import json
import math
import os
import sys

import ezdxf
from shapely.geometry import Polygon
from shapely.validation import explain_validity


ROOT = DATA_ROOT / "cad_dataset_v2"
BASE = WORKSPACE_ROOT
os.environ.setdefault("CAD2GRAPH_CONFIG", "src/config/settings_v2.yaml")
sys.path.insert(0, str(BASE / "CAD2Graph"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config.gt_constants import (  # noqa: E402
    DOOR_LAYERS,
    FUNCTIONAL_ELEMENT_MAP,
    LAYER_SEMANTIC_MAP,
)
from audit_dataset import segments_of, signature  # noqa: E402


def is_gt(layer):
    upper = layer.upper()
    return upper.startswith("GT_") or upper in LAYER_SEMANTIC_MAP


def room_points(entity):
    if entity.dxftype() == "LWPOLYLINE":
        return [(p[0], p[1]) for p in entity.get_points("xy")]
    if entity.dxftype() == "POLYLINE":
        return [(v.dxf.location.x, v.dxf.location.y) for v in entity.vertices]
    if entity.dxftype() == "LINE":
        return [
            (entity.dxf.start.x, entity.dxf.start.y),
            (entity.dxf.end.x, entity.dxf.end.y),
        ]
    return []


def inspect(row):
    raw_path = resolve_source(row["raw_path"])
    gt_path = resolve_source(row["gt_path"])
    raw_doc = ezdxf.readfile(raw_path)
    gt_doc = ezdxf.readfile(gt_path)
    raw_audit = raw_doc.audit()
    gt_audit = gt_doc.audit()
    raw_leaks = Counter(
        entity.dxf.layer
        for block in raw_doc.blocks
        for entity in block
        if is_gt(entity.dxf.layer)
    )
    rooms = []
    room_boxes = []
    gt_layers = Counter()
    for entity in gt_doc.modelspace():
        layer = entity.dxf.layer.upper()
        if not is_gt(layer):
            continue
        gt_layers[layer] += 1
        if layer in DOOR_LAYERS or layer in FUNCTIONAL_ELEMENT_MAP:
            continue
        points = room_points(entity)
        closed = bool(getattr(entity, "closed", False)) if entity.dxftype() == "LWPOLYLINE" else bool(getattr(entity, "is_closed", False))
        gap = math.dist(points[0], points[-1]) if len(points) >= 2 else None
        issue = ""
        valid = False
        area = 0.0
        if len(points) < 3:
            issue = "fewer_than_three_vertices"
        else:
            polygon = Polygon(points)
            valid = bool(polygon.is_valid and polygon.area > 0)
            area = polygon.area
            issue = "" if valid else explain_validity(polygon)
            room_boxes.append(list(polygon.bounds))
        rooms.append(
            {
                "drawing_id": row["drawing_id"],
                "handle": entity.dxf.handle,
                "layer": entity.dxf.layer,
                "semantic": LAYER_SEMANTIC_MAP.get(layer, "Unknown"),
                "entity_type": entity.dxftype(),
                "vertices": len(points),
                "valid": valid,
                "geometry_issue": issue,
                "explicitly_closed": closed,
                "closure_gap": gap,
                "area_drawing_units2": area,
            }
        )
    segments, _, _ = segments_of(gt_doc)
    _, _, geometry_bounds = signature(segments)
    extent = None
    large_extent = False
    if room_boxes and geometry_bounds:
        room_bounds = [
            min(box[0] for box in room_boxes),
            min(box[1] for box in room_boxes),
            max(box[2] for box in room_boxes),
            max(box[3] for box in room_boxes),
        ]
        width_ratio = (geometry_bounds[2] - geometry_bounds[0]) / max(room_bounds[2] - room_bounds[0], 1)
        height_ratio = (geometry_bounds[3] - geometry_bounds[1]) / max(room_bounds[3] - room_bounds[1], 1)
        large_extent = max(width_ratio, height_ratio) > 2.0
        extent = {
            "room_annotation_bbox": room_bounds,
            "non_gt_geometry_bbox": geometry_bounds,
            "width_ratio": width_ratio,
            "height_ratio": height_ratio,
        }
    unknown = {layer: count for layer, count in gt_layers.items() if layer not in LAYER_SEMANTIC_MAP and layer not in DOOR_LAYERS and layer not in FUNCTIONAL_ELEMENT_MAP}
    flags = []
    if raw_audit.errors or gt_audit.errors:
        flags.append("dxf_audit_error")
    if raw_leaks:
        flags.append("raw_contains_gt_layer")
    if any(not room["valid"] for room in rooms):
        flags.append("invalid_room_geometry")
    if any(not room["explicitly_closed"] for room in rooms):
        flags.append("open_room_polyline")
    if any(not room["explicitly_closed"] and (room["closure_gap"] or 0) > 1 for room in rooms):
        flags.append("open_room_gap_gt_1")
    if unknown:
        flags.append("unmapped_gt_layer")
    if large_extent:
        flags.append("large_geometry_extent")
    return {
        "drawing_id": row["drawing_id"],
        "canonical_source": row["canonical_source"],
        "raw_path": row["raw_path"],
        "gt_path": row["gt_path"],
        "raw_audit_errors": len(raw_audit.errors),
        "gt_audit_errors": len(gt_audit.errors),
        "raw_gt_layer_leaks": dict(raw_leaks),
        "room_count": len(rooms),
        "invalid_room_count": sum(not room["valid"] for room in rooms),
        "open_room_count": sum(not room["explicitly_closed"] for room in rooms),
        "open_gap_gt_1_count": sum(not room["explicitly_closed"] and (room["closure_gap"] or 0) > 1 for room in rooms),
        "unknown_gt_layers": unknown,
        "insunits_raw": raw_doc.units,
        "insunits_gt": gt_doc.units,
        "large_geometry_extent": large_extent,
        "extent_diagnostic": extent,
        "quality_flags": flags,
        "rooms": rooms,
    }


if __name__ == "__main__":
    manifest = json.loads((ROOT / "metadata/canonical_pairs.json").read_text(encoding="utf-8"))
    results = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for index, result in enumerate(pool.map(inspect, manifest["rows"]), 1):
            results.append(result)
            if index % 20 == 0:
                print(f"Canonical audit {index}/{len(manifest['rows'])}", flush=True)
    issues = []
    for result in results:
        for room in result.pop("rooms"):
            if not room["valid"] or not room["explicitly_closed"] or room["semantic"] == "Unknown":
                issues.append(room)
    summary = {
        "drawings": len(results),
        "read_only": True,
        "raw_gt_layer_leak_drawings": sum(bool(result["raw_gt_layer_leaks"]) for result in results),
        "invalid_rooms": sum(result["invalid_room_count"] for result in results),
        "drawings_with_invalid_rooms": sum(result["invalid_room_count"] > 0 for result in results),
        "open_rooms": sum(result["open_room_count"] for result in results),
        "open_gap_gt_1": sum(result["open_gap_gt_1_count"] for result in results),
        "large_extent_drawings": sum(result["large_geometry_extent"] for result in results),
        "unmapped_layer_drawings": sum(bool(result["unknown_gt_layers"]) for result in results),
        "dxf_audit_error_drawings": sum(bool(result["raw_audit_errors"] or result["gt_audit_errors"]) for result in results),
        "policy": "Issues are reported only. No DXF geometry or extent is modified.",
    }
    payload = {"summary": summary, "drawings": results, "room_issues": issues}
    (ROOT / "reports/canonical_quality_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    drawing_rows = []
    for result in results:
        drawing_rows.append({
            key: ";".join(value) if isinstance(value, list) else value
            for key, value in result.items()
            if key != "extent_diagnostic"
        })
    with (ROOT / "reports/canonical_quality_drawings.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(drawing_rows[0]))
        writer.writeheader()
        writer.writerows(drawing_rows)
    with (ROOT / "reports/canonical_room_issues.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(issues[0]) if issues else ["drawing_id"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(issues)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
