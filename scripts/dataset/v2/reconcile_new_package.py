"""Reconcile CADSpace-140-dxf with cad_dataset_v2 without modifying either source.

The report compares stable, content-oriented signatures rather than DXF bytes:
non-GT linework, GT room/door geometry, semantic layers, and raw/GT pairing.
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
import re
import sys

import ezdxf
from ezdxf import disassemble, path as ezpath


ROOT = DATA_ROOT / "cad_dataset_v2"
BASE = WORKSPACE_ROOT
NEW_ROOT = DATA_ROOT / "sources" / "CADSpace-140-dxf"
NEW_RAW = NEW_ROOT / "CADSpace140_raw_dxf"
NEW_GT = NEW_ROOT / "CADSpace140_GT_dxf"

ALIASES = {
    "GT_公共走道": "PublicCorridor",
    "GT_公共过道": "PublicCorridor",
    "GT_公区走道": "PublicCorridor",
    "GT_储藏室": "StorageRoom",
    "GT-储藏室": "StorageRoom",
    "GT_水电机房": "EquipmentRoom",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_gt(layer: str) -> bool:
    upper = layer.upper()
    return upper.startswith("GT_") or upper.startswith("GT-")


def drawing_id(group: str, stem: str) -> str:
    people = {
        "G1_Dong": ("dong", "DongSuite"),
        "G2_Liu": ("liu", "LiuSuite"),
        "G3_Peng": ("peng", "PengSuite"),
        "G4_Wang": ("wang", "WangSuite"),
    }
    if group in people:
        slug, prefix = people[group]
        clean = stem.replace("_annotated", "")
        match = re.fullmatch(re.escape(prefix) + r"(\d+)-(\d+)", clean)
        if not match:
            raise ValueError(f"Unexpected file name: {group}/{stem}")
        family, index = map(int, match.groups())
        return f"{slug}_1t{family}_{index:03d}"
    if group == "G5_WangXY":
        clean = stem.replace("_annotated", "")
        match = re.fullmatch(r"(\d+)suite \((\d+)\)", clean)
        if not match:
            raise ValueError(f"Unexpected file name: {group}/{stem}")
        family, index = map(int, match.groups())
        return f"{family}suite ({index})"
    raise ValueError(f"Unexpected group: {group}")


def discover_new_pairs() -> dict[str, dict[str, str]]:
    pairs: dict[str, dict[str, str]] = {}
    for kind, folder in (("raw", NEW_RAW), ("gt", NEW_GT)):
        for path in sorted(folder.rglob("*.dxf")):
            rel = path.relative_to(folder)
            key = drawing_id(rel.parts[0], path.stem)
            if kind in pairs.setdefault(key, {}):
                raise RuntimeError(f"Duplicate {kind} mapping for {key}")
            pairs[key][kind] = str(path)
    return pairs


def canonical_cycle(points: list[tuple[float, float]]) -> tuple:
    pts = [(round(float(x), 3), round(float(y), 3)) for x, y in points]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    if not pts:
        return ()
    variants = []
    for seq in (pts, list(reversed(pts))):
        for i in range(len(seq)):
            variants.append(tuple(seq[i:] + seq[:i]))
    return min(variants)


def entity_points(entity) -> list[tuple[float, float]]:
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


def non_gt_segments(doc) -> list[tuple[float, float, float, float]]:
    source = [
        entity
        for entity in doc.modelspace()
        if not is_gt(entity.dxf.layer)
        and entity.dxftype()
        not in {
            "DIMENSION",
            "ARC_DIMENSION",
            "LEADER",
            "MULTILEADER",
            "HATCH",
            "TEXT",
            "MTEXT",
            "POINT",
        }
    ]
    segments = []
    for entity in disassemble.recursive_decompose(source):
        if entity.dxftype() in {"TEXT", "MTEXT", "HATCH", "POINT", "ATTDEF", "ATTRIB"}:
            continue
        if is_gt(entity.dxf.layer):
            continue
        try:
            vertices = list(ezpath.make_path(entity).flattening(distance=2.0, segments=8))
        except Exception:
            continue
        for left, right in zip(vertices, vertices[1:]):
            if (left - right).magnitude <= 1e-8:
                continue
            ends = sorted(
                [
                    (round(left.x, 3), round(left.y, 3)),
                    (round(right.x, 3), round(right.y, 3)),
                ]
            )
            segments.append((*ends[0], *ends[1]))
    return sorted(segments)


def digest(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def inspect(path_string: str) -> dict:
    path = Path(path_string)
    result = {"path": path_string, "bytes": path.stat().st_size, "sha256": sha256(path)}
    try:
        doc = ezdxf.readfile(path)
        audit = doc.audit()
        model = doc.modelspace()
        segments = non_gt_segments(doc)
        gt_entities = []
        gt_layers = Counter()
        for entity in model:
            layer = entity.dxf.layer.upper()
            if not is_gt(layer):
                continue
            gt_layers[layer] += 1
            points = entity_points(entity)
            gt_entities.append((layer, entity.dxftype(), canonical_cycle(points)))
        gt_entities.sort()
        result.update(
            status="readable",
            dxfversion=doc.dxfversion,
            insunits=doc.units,
            audit_errors=len(audit.errors),
            model_entities=len(model),
            non_gt_segment_count=len(segments),
            non_gt_signature=digest(segments),
            non_gt_segments=segments,
            gt_entity_count=len(gt_entities),
            gt_signature=digest(gt_entities),
            gt_entities=gt_entities,
            gt_layers=dict(gt_layers),
        )
    except Exception as exc:
        result.update(status="failed", error=repr(exc))
    return result


def similarity(left: list, right: list) -> dict[str, float | bool]:
    a, b = set(map(tuple, left)), set(map(tuple, right))
    common = len(a & b)
    union = len(a | b)
    return {
        "same": a == b,
        "jaccard": common / union if union else 1.0,
        "left_coverage": common / len(a) if a else (1.0 if not b else 0.0),
        "right_coverage": common / len(b) if b else (1.0 if not a else 0.0),
    }


def main() -> None:
    manifest = load_json(ROOT / "metadata/manifest.json")
    new_pairs = discover_new_pairs()
    current = {
        row["drawing_id"]: {
            "raw": str(ROOT / row["raw_path"]),
            "gt": str(ROOT / row["annotated_path"]),
        }
        for row in manifest
    }
    expected = set(current)
    if set(new_pairs) != expected:
        raise RuntimeError(
            f"Mapping mismatch: missing={sorted(expected-set(new_pairs))}, "
            f"extra={sorted(set(new_pairs)-expected)}"
        )
    if any(set(pair) != {"raw", "gt"} for pair in new_pairs.values()):
        raise RuntimeError("At least one new drawing lacks raw or GT")

    jobs = []
    for key in sorted(expected):
        for source, pair in (("new", new_pairs[key]), ("current", current[key])):
            for kind in ("raw", "gt"):
                jobs.append((key, source, kind, pair[kind]))
    inspected = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(inspect, job[3]) for job in jobs]
        for index, (job, future) in enumerate(zip(jobs, futures), 1):
            inspected[job[:3]] = future.result()
            if index % 40 == 0:
                print(f"Inspected {index}/{len(jobs)}", flush=True)

    rows = []
    details = []
    for key in sorted(expected):
        nraw = inspected[(key, "new", "raw")]
        ngt = inspected[(key, "new", "gt")]
        craw = inspected[(key, "current", "raw")]
        cgt = inspected[(key, "current", "gt")]
        if any(item["status"] != "readable" for item in (nraw, ngt, craw, cgt)):
            decision = "manual_review_unreadable"
        else:
            new_pair = similarity(nraw["non_gt_segments"], ngt["non_gt_segments"])
            current_pair = similarity(craw["non_gt_segments"], cgt["non_gt_segments"])
            raw_compare = similarity(nraw["non_gt_segments"], craw["non_gt_segments"])
            gt_line_compare = similarity(ngt["non_gt_segments"], cgt["non_gt_segments"])
            gt_compare = similarity(ngt["gt_entities"], cgt["gt_entities"])
            if new_pair["same"] and raw_compare["same"] and gt_compare["same"]:
                decision = "equivalent_prefer_new_package"
            elif new_pair["same"] and new_pair["jaccard"] >= current_pair["jaccard"]:
                decision = "prefer_new_package_changed_content"
            elif current_pair["same"]:
                decision = "keep_current_v2_pair_mismatch_in_new"
            else:
                decision = "manual_review_pair_mismatch"
        comparisons = {
            "new_raw_vs_new_gt_linework": similarity(nraw.get("non_gt_segments", []), ngt.get("non_gt_segments", [])),
            "current_raw_vs_current_gt_linework": similarity(craw.get("non_gt_segments", []), cgt.get("non_gt_segments", [])),
            "new_raw_vs_current_raw": similarity(nraw.get("non_gt_segments", []), craw.get("non_gt_segments", [])),
            "new_gt_vs_current_gt_linework": similarity(ngt.get("non_gt_segments", []), cgt.get("non_gt_segments", [])),
            "new_gt_vs_current_gt_annotations": similarity(ngt.get("gt_entities", []), cgt.get("gt_entities", [])),
        }
        rows.append(
            {
                "drawing_id": key,
                "decision": decision,
                "new_pair_same": comparisons["new_raw_vs_new_gt_linework"]["same"],
                "new_pair_jaccard": comparisons["new_raw_vs_new_gt_linework"]["jaccard"],
                "current_pair_same": comparisons["current_raw_vs_current_gt_linework"]["same"],
                "raw_same": comparisons["new_raw_vs_current_raw"]["same"],
                "raw_jaccard": comparisons["new_raw_vs_current_raw"]["jaccard"],
                "gt_linework_same": comparisons["new_gt_vs_current_gt_linework"]["same"],
                "gt_annotation_same": comparisons["new_gt_vs_current_gt_annotations"]["same"],
                "gt_annotation_jaccard": comparisons["new_gt_vs_current_gt_annotations"]["jaccard"],
                "new_gt_entities": ngt.get("gt_entity_count", 0),
                "current_gt_entities": cgt.get("gt_entity_count", 0),
            }
        )
        for item in (nraw, ngt, craw, cgt):
            item.pop("non_gt_segments", None)
            item.pop("gt_entities", None)
        details.append(
            {
                "drawing_id": key,
                "decision": decision,
                "comparisons": comparisons,
                "new": {"raw": nraw, "gt": ngt},
                "current": {"raw": craw, "gt": cgt},
            }
        )

    report_dir = ROOT / "reports/reconciliation"
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(report_dir / "new_vs_v2.json", details)
    fields = list(rows[0])
    with (report_dir / "new_vs_v2.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "drawings": len(rows),
        "decision_counts": dict(Counter(row["decision"] for row in rows)),
        "new_pairs_same_linework": sum(row["new_pair_same"] for row in rows),
        "current_pairs_same_linework": sum(row["current_pair_same"] for row in rows),
        "new_vs_current_raw_same": sum(row["raw_same"] for row in rows),
        "new_vs_current_gt_annotations_same": sum(row["gt_annotation_same"] for row in rows),
        "policy": (
            "Prefer the newly supplied explicit raw/GT pair when its non-GT linework matches. "
            "Keep the package immutable and apply cleanup only to canonical derived copies."
        ),
    }
    write_json(report_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
