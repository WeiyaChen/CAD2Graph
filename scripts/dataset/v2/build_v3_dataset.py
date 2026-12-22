"""Build immutable cad_dataset_v3 from the reviewed v2 canonical selection."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys as _layout_sys
_layout_sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.dataset.layout import DATA_ROOT, PROJECT_ROOT, WORKSPACE_ROOT, resolve_source
import csv
import hashlib
import json
import shutil

import ezdxf


BASE = WORKSPACE_ROOT
V2 = DATA_ROOT / "cad_dataset_v2"
V3 = DATA_ROOT / "cad_dataset_v3"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def is_gt(layer: str) -> bool:
    upper = layer.upper()
    return upper.startswith("GT_") or upper == "GT-储藏室"


def copy_verified(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise RuntimeError(f"Refusing to overwrite differing v3 file: {destination}")
    else:
        shutil.copy2(source, destination)
    source_hash = sha256(source)
    if source_hash != sha256(destination):
        raise RuntimeError(f"Copy verification failed: {destination}")
    return source_hash


def main() -> None:
    canonical = load(V2 / "metadata/canonical_pairs.json")
    audit = load(V2 / "reports/canonical_quality_audit.json")
    audit_by_id = {row["drawing_id"]: row for row in audit["drawings"]}
    if V3.exists() and any(V3.iterdir()):
        raise RuntimeError(f"Refusing to build into non-empty directory: {V3}")
    for folder in ("raw", "annotated", "metadata", "reports"):
        (V3 / folder).mkdir(parents=True, exist_ok=True)

    rows = []
    for index, row in enumerate(canonical["rows"], 1):
        key = row["drawing_id"]
        source_raw = resolve_source(row["raw_path"])
        source_gt = resolve_source(row["gt_path"])
        target_raw = V3 / "raw" / f"{key}.dxf"
        target_gt = V3 / "annotated" / f"{key}_annotated.dxf"
        raw_hash = copy_verified(source_raw, target_raw)
        gt_hash = copy_verified(source_gt, target_gt)
        quality = audit_by_id[key]
        rows.append(
            {
                "drawing_id": key,
                "canonical_source": row["canonical_source"],
                "selection_decision": row["selection_decision"],
                "source_raw_path": row["raw_path"],
                "source_gt_path": row["gt_path"],
                "source_raw_sha256": row["raw_sha256"],
                "source_gt_sha256": row["gt_sha256"],
                "raw_path": target_raw.relative_to(V3).as_posix(),
                "gt_path": target_gt.relative_to(V3).as_posix(),
                "raw_sha256": raw_hash,
                "gt_sha256": gt_hash,
                "raw_gt_linework_same": row["raw_gt_linework_same"],
                "raw_gt_linework_jaccard": row["raw_gt_linework_jaccard"],
                "review_status": row["review_status"],
                "quality_flags": quality["quality_flags"],
                "room_count": quality["room_count"],
                "invalid_room_count": quality["invalid_room_count"],
                "open_room_count": quality["open_room_count"],
                "open_gap_gt_1_count": quality["open_gap_gt_1_count"],
                "large_geometry_extent": quality["large_geometry_extent"],
                "evaluation_exclusion": "",
                "corrected_version": "",
            }
        )
        if index % 20 == 0:
            print(f"Copied {index}/{len(canonical['rows'])}", flush=True)

    metadata = {
        "dataset_version": "v3",
        "created_from": "cad_dataset_v2/metadata/canonical_pairs.json",
        "policy": canonical["policy"],
        "drawings": len(rows),
        "source_counts": dict(Counter(row["canonical_source"] for row in rows)),
        "rows": rows,
    }
    write_json(V3 / "metadata/manifest.json", metadata)
    with (V3 / "metadata/manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ";".join(value) if isinstance(value, list) else value for key, value in row.items()})
    shutil.copy2(V2 / "metadata/canonical_pairs.json", V3 / "metadata/source_canonical_pairs.json")
    shutil.copy2(V2 / "metadata/canonical_pairs.csv", V3 / "metadata/source_canonical_pairs.csv")
    shutil.copy2(V2 / "metadata/layer_semantics.json", V3 / "metadata/layer_semantics_v2.json")
    for name in (
        "canonical_quality_audit.json",
        "canonical_quality_drawings.csv",
        "canonical_room_issues.csv",
        "delivery_verification.json",
    ):
        shutil.copy2(V2 / "reports" / name, V3 / "reports" / ("source_v2_" + name))
        if name.startswith("canonical_"):
            shutil.copy2(V2 / "reports" / name, V3 / "reports" / name)
    shutil.copytree(
        V2 / "reports/reconciliation",
        V3 / "reports/reconciliation",
        dirs_exist_ok=True,
    )

    errors = []
    raw_files = list((V3 / "raw").glob("*.dxf"))
    gt_files = list((V3 / "annotated").glob("*.dxf"))
    if len(raw_files) != 140:
        errors.append(f"raw_count:{len(raw_files)}")
    if len(gt_files) != 140:
        errors.append(f"gt_count:{len(gt_files)}")
    raw_leaks = {}
    audit_errors = []
    for index, row in enumerate(rows, 1):
        raw_path = V3 / row["raw_path"]
        gt_path = V3 / row["gt_path"]
        if sha256(raw_path) != row["raw_sha256"] or sha256(gt_path) != row["gt_sha256"]:
            errors.append(f"hash_mismatch:{row['drawing_id']}")
            continue
        raw_doc = ezdxf.readfile(raw_path)
        gt_doc = ezdxf.readfile(gt_path)
        if raw_doc.audit().errors or gt_doc.audit().errors:
            audit_errors.append(row["drawing_id"])
        leaked = Counter(
            entity.dxf.layer
            for block in raw_doc.blocks
            for entity in block
            if is_gt(entity.dxf.layer)
        )
        if leaked:
            raw_leaks[row["drawing_id"]] = dict(leaked)
        if index % 20 == 0:
            print(f"Verified {index}/{len(rows)}", flush=True)
    if audit_errors:
        errors.append(f"audit_errors:{len(audit_errors)}")
    if raw_leaks:
        errors.append(f"raw_gt_layer_leaks:{len(raw_leaks)}")
    verification = {
        "status": "passed" if not errors else "failed",
        "dataset_version": "v3",
        "drawings": len(rows),
        "raw_files": len(raw_files),
        "gt_files": len(gt_files),
        "hashes_verified": 2 * len(rows),
        "dxf_audit_error_drawings": audit_errors,
        "raw_gt_layer_leaks": raw_leaks,
        "errors": errors,
        "scope": "Copy/hash/readability/leak verification only; annotation issues remain report-only.",
    }
    write_json(V3 / "reports/build_verification.json", verification)
    # Build script is maintained in CAD2Graph/scripts/dataset; no code copy in data.
    readme = """# cad_dataset_v3

本版本由 `cad_dataset_v2/metadata/canonical_pairs.json` 的140对选择生成：95对来自
`CADSpace-140-dxf`，45对保留 v2 自洽配对。`raw/` 与 `annotated/` 是源文件的逐字节
校验副本，没有自动修复、自交拆分、退化轮廓删除或基于 GT bbox 的 raw 裁剪。

`GT-储藏室` 仅由 CAD2Graph `settings_v3.yaml` 在读取时映射为 `StorageRoom`。
无效/开放轮廓与范围异常保留在 `reports/` 中，人工修订必须另建 `corrected_v1`。

正式实验应使用 `raw/` 作为唯一模型输入，`annotated/` 只用于生成评分 GT。
"""
    (V3 / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(verification, ensure_ascii=False, indent=2), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
