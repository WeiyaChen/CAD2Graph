"""Write a reference-only canonical raw/GT selection; never copy or edit DXFs."""
from collections import Counter
from pathlib import Path
import sys as _layout_sys
_layout_sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.dataset.layout import DATA_ROOT, PROJECT_ROOT, WORKSPACE_ROOT, resolve_source
import csv
import hashlib
import json

from reconcile_new_package import ROOT, BASE, discover_new_pairs


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(BASE.resolve()).as_posix()


if __name__ == "__main__":
    existing = {row["drawing_id"]: row for row in load(ROOT / "metadata/manifest.json")}
    reconciliation = load(ROOT / "reports/reconciliation/new_vs_v2.json")
    new_pairs = discover_new_pairs()
    rows = []
    for item in reconciliation:
        key = item["drawing_id"]
        decision = item["decision"]
        if decision in {"equivalent_prefer_new_package", "prefer_new_package_changed_content"}:
            raw = Path(new_pairs[key]["raw"])
            gt = Path(new_pairs[key]["gt"])
            source = "CADSpace-140-dxf"
            review_status = "needs_review_new_source"
        elif decision == "keep_current_v2_pair_mismatch_in_new":
            raw = ROOT / existing[key]["raw_path"]
            gt = ROOT / existing[key]["annotated_path"]
            source = "cad_dataset_v2"
            review_status = "needs_review_existing_v2"
        else:
            raise RuntimeError(f"Unresolved decision for {key}: {decision}")
        comparisons = item["comparisons"]
        rows.append(
            {
                "drawing_id": key,
                "canonical_source": source,
                "raw_path": relative(raw),
                "gt_path": relative(gt),
                "raw_sha256": sha256(raw),
                "gt_sha256": sha256(gt),
                "selection_decision": decision,
                "raw_gt_linework_same": comparisons[
                    "new_raw_vs_new_gt_linework" if source == "CADSpace-140-dxf" else "current_raw_vs_current_gt_linework"
                ]["same"],
                "raw_gt_linework_jaccard": comparisons[
                    "new_raw_vs_new_gt_linework" if source == "CADSpace-140-dxf" else "current_raw_vs_current_gt_linework"
                ]["jaccard"],
                "review_status": review_status,
                "evaluation_exclusion": "",
                "corrected_version": "",
            }
        )

    metadata = {
        "version": "canonical_selection_v1",
        "policy": {
            "meaning": "Canonical selects immutable raw/GT source pairs; it is not a cleaned copy.",
            "raw_gt_immutable": True,
            "automatic_gt_geometry_repair": False,
            "gt_bbox_raw_cropping": False,
            "invalid_geometry_policy": "Report only until human review; corrections go to corrected_v1 or later.",
            "runtime_layer_aliases": {"GT-储藏室": "StorageRoom"},
        },
        "drawings": len(rows),
        "source_counts": dict(Counter(row["canonical_source"] for row in rows)),
        "rows": rows,
    }
    target = ROOT / "metadata/canonical_pairs.json"
    target.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    with (ROOT / "metadata/canonical_pairs.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({key: metadata[key] for key in ("version", "drawings", "source_counts")}, ensure_ascii=False))
