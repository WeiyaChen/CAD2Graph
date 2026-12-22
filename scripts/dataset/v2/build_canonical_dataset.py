"""Build cleaned canonical raw/GT pairs from the reconciliation decision.

Sources stay immutable.  Outputs replace cad_dataset_v2/raw and annotated and are
fully described by reports/canonical_cleanup.{json,csv}.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys as _layout_sys
_layout_sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.dataset.layout import DATA_ROOT, PROJECT_ROOT, WORKSPACE_ROOT, resolve_source
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile

import ezdxf
from ezdxf import bbox
from shapely.geometry import Polygon, MultiPolygon, GeometryCollection

from reconcile_new_package import discover_new_pairs, is_gt


ROOT = DATA_ROOT / "cad_dataset_v2"

DOOR_LAYERS = {"GT_DOOR", "GT_门"}
FUNCTION_LAYERS = {
    "GT_SINK", "GT_水槽", "GT_BATHTUB", "GT_浴缸", "GT_BATH", "GT_洗浴区",
    "GT_GASSTOVE", "GT_燃气灶", "GT_TOILET", "GT_便器",
}
LAYER_RENAMES = {"GT-储藏室": "GT_储藏室"}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def room_points(entity) -> list[tuple[float, float]]:
    if entity.dxftype() == "LWPOLYLINE":
        return [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
    if entity.dxftype() == "POLYLINE":
        return [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in entity.vertices]
    if entity.dxftype() == "LINE":
        return [
            (float(entity.dxf.start.x), float(entity.dxf.start.y)),
            (float(entity.dxf.end.x), float(entity.dxf.end.y)),
        ]
    return []


def dedupe(points: list[tuple[float, float]]) -> list[tuple[int, int]]:
    result = []
    for x, y in points:
        point = (round(x), round(y))
        if not result or point != result[-1]:
            result.append(point)
    if len(result) > 1 and result[0] == result[-1]:
        result.pop()
    return result


def polygon_parts(geometry) -> list[Polygon]:
    if geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)
    if isinstance(geometry, GeometryCollection):
        return [part for part in geometry.geoms if isinstance(part, Polygon)]
    return []


def integer_valid_parts(points: list[tuple[float, float]]) -> list[list[tuple[int, int]]]:
    rounded = dedupe(points)
    if len(set(rounded)) < 3:
        return []
    geometry = Polygon(rounded)
    if not geometry.is_valid or geometry.area <= 0:
        geometry = geometry.buffer(0)
    output = []
    for part in polygon_parts(geometry):
        candidate = dedupe(list(part.exterior.coords))
        if len(set(candidate)) < 3:
            continue
        check = Polygon(candidate)
        if not check.is_valid or check.area <= 0:
            check = check.buffer(0)
            nested = polygon_parts(check)
            if len(nested) != 1:
                for item in nested:
                    nested_points = dedupe(list(item.exterior.coords))
                    if len(set(nested_points)) >= 3:
                        nested_check = Polygon(nested_points)
                        if nested_check.is_valid and nested_check.area > 0:
                            output.append(nested_points)
                continue
            candidate = dedupe(list(nested[0].exterior.coords))
            check = Polygon(candidate)
        if check.is_valid and check.area > 0:
            output.append(candidate)
    return output


def rename_layers(doc) -> Counter:
    changed = Counter()
    for block in doc.blocks:
        for entity in block:
            old = entity.dxf.layer.upper()
            if old in LAYER_RENAMES:
                entity.dxf.layer = LAYER_RENAMES[old]
                changed[f"{old}->{LAYER_RENAMES[old]}"] += 1
            if entity.dxftype() == "INSERT":
                for attrib in entity.attribs:
                    old = attrib.dxf.layer.upper()
                    if old in LAYER_RENAMES:
                        attrib.dxf.layer = LAYER_RENAMES[old]
                        changed[f"{old}->{LAYER_RENAMES[old]}"] += 1
    for old, new in LAYER_RENAMES.items():
        if old in doc.layers:
            if new not in doc.layers:
                doc.layers.new(new)
            doc.layers.remove(old)
    return changed


def clean_rooms(doc) -> dict:
    model = doc.modelspace()
    rows = []
    removed = 0
    added = 0
    repaired = 0
    split = 0
    for entity in list(model):
        layer = entity.dxf.layer.upper()
        if not is_gt(layer) or layer in DOOR_LAYERS or layer in FUNCTION_LAYERS:
            continue
        points = room_points(entity)
        parts = integer_valid_parts(points)
        before_type = entity.dxftype()
        before_vertices = len(points)
        handle = entity.dxf.handle
        if not parts:
            model.delete_entity(entity)
            removed += 1
            rows.append({
                "handle": handle,
                "layer": layer,
                "action": "removed_unrepairable_room",
                "before_type": before_type,
                "before_vertices": before_vertices,
                "after_parts": 0,
            })
            continue
        original_rounded = dedupe(points)
        needs_rewrite = (
            before_type != "LWPOLYLINE"
            or not bool(getattr(entity, "closed", False))
            or len(parts) != 1
            or tuple(parts[0]) != tuple(original_rounded)
        )
        if not needs_rewrite:
            entity.closed = True
            continue
        attrs = {"layer": LAYER_RENAMES.get(layer, layer)}
        for name in ("color", "linetype", "lineweight"):
            try:
                attrs[name] = getattr(entity.dxf, name)
            except Exception:
                pass
        model.delete_entity(entity)
        for part in parts:
            model.add_lwpolyline(part, close=True, dxfattribs=attrs)
            added += 1
        repaired += 1
        if len(parts) > 1:
            split += 1
        rows.append({
            "handle": handle,
            "layer": layer,
            "action": "split_repaired_room" if len(parts) > 1 else "repaired_room",
            "before_type": before_type,
            "before_vertices": before_vertices,
            "after_parts": len(parts),
            "after_vertices": ";".join(str(len(part)) for part in parts),
        })
    return {
        "rooms_rewritten": repaired,
        "room_entities_added": added,
        "rooms_split": split,
        "rooms_removed_unrepairable": removed,
        "room_actions": rows,
    }


def gt_room_bounds(doc):
    boxes = []
    for entity in doc.modelspace():
        layer = entity.dxf.layer.upper()
        if not is_gt(layer) or layer in DOOR_LAYERS or layer in FUNCTION_LAYERS:
            continue
        points = room_points(entity)
        if len(points) >= 3:
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]
            boxes.append((min(xs), min(ys), max(xs), max(ys)))
    if not boxes:
        return None
    return (
        min(item[0] for item in boxes),
        min(item[1] for item in boxes),
        max(item[2] for item in boxes),
        max(item[3] for item in boxes),
    )


def padded_bounds(bounds):
    xmin, ymin, xmax, ymax = bounds
    width, height = xmax - xmin, ymax - ymin
    margin = max(5000.0, 0.20 * max(width, height))
    return xmin - margin, ymin - margin, xmax + margin, ymax + margin


def intersects(left, right) -> bool:
    return not (
        left[2] < right[0]
        or left[0] > right[2]
        or left[3] < right[1]
        or left[1] > right[3]
    )


def crop_far_entities(doc, window) -> dict:
    model = doc.modelspace()
    removed = Counter()
    removed_handles = []
    try:
        whole = bbox.extents(model, fast=True)
    except Exception:
        whole = None
    if whole is not None and whole.has_data:
        whole_bounds = (whole.extmin.x, whole.extmin.y, whole.extmax.x, whole.extmax.y)
        if (
            whole_bounds[0] >= window[0]
            and whole_bounds[1] >= window[1]
            and whole_bounds[2] <= window[2]
            and whole_bounds[3] <= window[3]
        ):
            return {
                "cropped_entities": 0,
                "cropped_entity_types": {},
                "cropped_handles": [],
            }
    for entity in list(model):
        if is_gt(entity.dxf.layer):
            continue
        try:
            extents = bbox.extents([entity], fast=True)
        except Exception:
            continue
        if not extents.has_data:
            continue
        entity_bounds = (
            extents.extmin.x,
            extents.extmin.y,
            extents.extmax.x,
            extents.extmax.y,
        )
        if not intersects(entity_bounds, window):
            removed[entity.dxftype()] += 1
            removed_handles.append(entity.dxf.handle)
            model.delete_entity(entity)
    return {
        "cropped_entities": sum(removed.values()),
        "cropped_entity_types": dict(removed),
        "cropped_handles": removed_handles,
    }


def remove_gt(doc) -> int:
    removed = 0
    for block in doc.blocks:
        for entity in list(block):
            if is_gt(entity.dxf.layer):
                block.delete_entity(entity)
                removed += 1
            elif entity.dxftype() == "INSERT":
                for attrib in list(entity.attribs):
                    if is_gt(attrib.dxf.layer):
                        entity.delete_attrib(attrib.dxf.tag)
                        removed += 1
    for layer in list(doc.layers):
        if is_gt(layer.dxf.name):
            doc.layers.remove(layer.dxf.name)
    return removed


def save_atomic(doc, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=destination.stem + ".", suffix=".dxf", dir=destination.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        doc.saveas(temporary)
        check = ezdxf.readfile(temporary)
        if check.audit().errors:
            raise RuntimeError(f"Saved DXF has audit errors: {destination}")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def process(job) -> dict:
    key, decision, source_raw, source_gt, destination_raw, destination_gt = job
    raw_doc = ezdxf.readfile(source_raw)
    gt_doc = ezdxf.readfile(source_gt)
    raw_audit = raw_doc.audit()
    gt_audit = gt_doc.audit()
    if raw_audit.errors or gt_audit.errors:
        raise RuntimeError(f"Unresolved source audit errors for {key}")

    renamed = rename_layers(gt_doc)
    room_result = clean_rooms(gt_doc)
    bounds = gt_room_bounds(gt_doc)
    if bounds is None:
        raise RuntimeError(f"No valid GT rooms remain for {key}")
    window = padded_bounds(bounds)
    raw_crop = crop_far_entities(raw_doc, window)
    gt_crop = crop_far_entities(gt_doc, window)
    # Defensive cleanup: explicit raw files should already be annotation-free.
    raw_gt_removed = remove_gt(raw_doc)

    save_atomic(gt_doc, Path(destination_gt))
    save_atomic(raw_doc, Path(destination_raw))

    check_raw = ezdxf.readfile(destination_raw)
    check_gt = ezdxf.readfile(destination_gt)
    leaked = sum(is_gt(entity.dxf.layer) for block in check_raw.blocks for entity in block)
    invalid = 0
    open_rooms = 0
    room_count = 0
    for entity in check_gt.modelspace():
        layer = entity.dxf.layer.upper()
        if not is_gt(layer) or layer in DOOR_LAYERS or layer in FUNCTION_LAYERS:
            continue
        room_count += 1
        points = room_points(entity)
        poly = Polygon(points) if len(points) >= 3 else None
        if poly is None or not poly.is_valid or poly.area <= 0:
            invalid += 1
        if not bool(getattr(entity, "closed", False)):
            open_rooms += 1
    return {
        "drawing_id": key,
        "canonical_source": "new_package" if decision != "keep_current_v2_pair_mismatch_in_new" else "current_v2_converted",
        "reconciliation_decision": decision,
        "source_raw": source_raw,
        "source_gt": source_gt,
        "canonical_raw": destination_raw,
        "canonical_gt": destination_gt,
        "canonical_raw_sha256": sha256(Path(destination_raw)),
        "canonical_gt_sha256": sha256(Path(destination_gt)),
        "layer_renames": dict(renamed),
        "gt_room_bounds": bounds,
        "crop_window": window,
        "raw_gt_entities_removed": raw_gt_removed,
        **{key: value for key, value in room_result.items() if key != "room_actions"},
        "room_actions": room_result["room_actions"],
        "raw_crop": raw_crop,
        "gt_crop": gt_crop,
        "postcheck_room_count": room_count,
        "postcheck_invalid_rooms": invalid,
        "postcheck_open_rooms": open_rooms,
        "postcheck_raw_gt_leaks": leaked,
    }


def main() -> None:
    manifest = load_json(ROOT / "metadata/manifest.json")
    reconciliation = load_json(ROOT / "reports/reconciliation/new_vs_v2.json")
    decisions = {item["drawing_id"]: item["decision"] for item in reconciliation}
    new_pairs = discover_new_pairs()
    jobs = []
    for row in manifest:
        key = row["drawing_id"]
        decision = decisions[key]
        if decision in {"equivalent_prefer_new_package", "prefer_new_package_changed_content"}:
            source_raw = new_pairs[key]["raw"]
            source_gt = new_pairs[key]["gt"]
        elif decision == "keep_current_v2_pair_mismatch_in_new":
            # converted is immutable and allows the raw member to be regenerated exactly.
            source_gt = str(ROOT / row["converted_dxf"])
            source_raw = source_gt
        else:
            raise RuntimeError(f"Unresolved reconciliation decision for {key}: {decision}")
        jobs.append(
            (
                key,
                decision,
                source_raw,
                source_gt,
                str(ROOT / row["raw_path"]),
                str(ROOT / row["annotated_path"]),
            )
        )

    results = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for index, result in enumerate(pool.map(process, jobs), 1):
            results.append(result)
            if index % 20 == 0:
                print(f"Canonical cleanup {index}/{len(jobs)}", flush=True)

    report = ROOT / "reports/canonical_cleanup.json"
    report.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    flat = []
    for result in results:
        flat.append(
            {
                "drawing_id": result["drawing_id"],
                "canonical_source": result["canonical_source"],
                "reconciliation_decision": result["reconciliation_decision"],
                "layer_renames": sum(result["layer_renames"].values()),
                "rooms_rewritten": result["rooms_rewritten"],
                "rooms_split": result["rooms_split"],
                "rooms_removed_unrepairable": result["rooms_removed_unrepairable"],
                "raw_cropped_entities": result["raw_crop"]["cropped_entities"],
                "gt_cropped_entities": result["gt_crop"]["cropped_entities"],
                "postcheck_room_count": result["postcheck_room_count"],
                "postcheck_invalid_rooms": result["postcheck_invalid_rooms"],
                "postcheck_open_rooms": result["postcheck_open_rooms"],
                "postcheck_raw_gt_leaks": result["postcheck_raw_gt_leaks"],
            }
        )
    with (ROOT / "reports/canonical_cleanup.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    summary = {
        "drawings": len(results),
        "canonical_source_counts": dict(Counter(item["canonical_source"] for item in results)),
        "layer_references_renamed": sum(sum(item["layer_renames"].values()) for item in results),
        "rooms_rewritten": sum(item["rooms_rewritten"] for item in results),
        "rooms_split": sum(item["rooms_split"] for item in results),
        "rooms_removed_unrepairable": sum(item["rooms_removed_unrepairable"] for item in results),
        "raw_cropped_entities": sum(item["raw_crop"]["cropped_entities"] for item in results),
        "gt_cropped_entities": sum(item["gt_crop"]["cropped_entities"] for item in results),
        "postcheck_invalid_rooms": sum(item["postcheck_invalid_rooms"] for item in results),
        "postcheck_open_rooms": sum(item["postcheck_open_rooms"] for item in results),
        "postcheck_raw_gt_leaks": sum(item["postcheck_raw_gt_leaks"] for item in results),
    }
    (ROOT / "reports/canonical_cleanup_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    raise SystemExit(
        "DISABLED: automatic GT geometry repair and GT-bbox-based raw cropping are not "
        "allowed for the canonical dataset. Use reconciliation reports and a reviewed "
        "corrected_* derivative instead."
    )
