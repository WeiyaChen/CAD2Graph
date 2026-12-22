"""Build and verify the managed shallow paper-results bundle.

The source experiment archives remain untouched.  Managed destination files
are refreshed when the selected paper benchmark changes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
ARCHIVE = OUTPUT / "server_archives" / "vfs_delivery_20260923"
GATE = ARCHIVE / "vfs_eval" / "adapter_gate_20260923"
SELECTED = GATE / "candidate" / "legacy"
CUBI = ARCHIVE / "vfs_runs" / "vecfloorseg_3080ti_200_bs4" / "CUBI" / "0"
DEST = OUTPUT / "paper_results"
PAPER_BENCH = OUTPUT / "bench_v4flash"
ALIAS = OUTPUT / "vfs_legacy_scores.json"
# Model weights are kept inside this project; environment overrides are optional.
WEIGHTS = Path(os.environ.get("CAD2GRAPH_VFS_WEIGHTS_DIR") or ROOT / "models/trained/VecFloorSeg")
SELECTED_WEIGHTS = Path(os.environ.get("CAD2GRAPH_VFS_SELECTED_WEIGHTS_DIR") or ROOT / "models/selected/VecFloorSeg")

EXPECTED_TABLE6 = {
    "VecFloorSeg|LLMMultiStage": {
        # Corrected DeepSeek-V4-Flash + enriched-topology rerun; GT of 6suite (3)/(4) re-registered 2026-09-27.
        "contour_coverage_after_acd": 0.7270354906054279,
        "accuracy_given_covered": 0.6647523330940417,
        "topology_precision": 0.2719399538106236,
        "topology_recall": 0.24569640062597808,
        "topology_f1": 0.2581529186078378,
    },
    "VecFloorSeg|SAGEE": {
        # SAGE-E folds retrained 2026-09-27 on the re-registered GT.
        "contour_coverage_after_acd": 0.5579331941544885,
        "accuracy_given_covered": 0.39476145930776424,
        "topology_precision": 0.23995656894679696,
        "topology_recall": 0.11528429838288994,
        "topology_f1": 0.15574348132487667,
    },
    "VecFloorSeg|TextMatching": {
        "contour_coverage_after_acd": 0.5579331941544885,
        "accuracy_given_covered": 0.40130963517305895,
        "topology_precision": 0.23995656894679696,
        "topology_recall": 0.11528429838288994,
        "topology_f1": 0.15574348132487667,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().relative_to(ROOT.parent.resolve()).as_posix()


def require_source(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing source file: {path}")


def copy_immutable(source: Path, target: Path, category: str, records: list[dict[str, Any]]) -> None:
    require_source(source)
    source_hash = sha256(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or not target.is_file() or sha256(target) != source_hash:
        shutil.copy2(source, target)
    target_hash = sha256(target)
    if source_hash != target_hash:
        raise RuntimeError(f"SHA-256 mismatch after copy: {source} -> {target}")
    records.append(
        {
            "category": category,
            "source": rel(source),
            "copy": rel(target),
            "bytes": target.stat().st_size,
            "sha256": target_hash,
        }
    )


def write_immutable(target: Path, content: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or not target.is_file() or target.read_bytes() != content:
        target.write_bytes(content)


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def extract_table6(scores: dict[str, Any]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for run_name in EXPECTED_TABLE6:
        run = scores["e2e_task"][run_name]
        aggregate = run["aggregate"]
        breakdown = run["breakdown"]
        topology = run["topology"]["aggregate"]
        rows[run_name] = {
            "n_drawings": run["n_drawings"],
            "n_gt": aggregate["n_gt"],
            "overall_accuracy": aggregate["accuracy"],
            "label_coverage": aggregate["coverage"],
            "contour_coverage_after_acd": breakdown["contour_coverage"],
            "accuracy_given_covered": breakdown["accuracy_given_covered"],
            "macro_f1": aggregate["macro_f1"],
            "weighted_f1": aggregate["weighted_f1"],
            "topology": {
                "precision": topology["precision"],
                "recall": topology["recall"],
                "f1": topology["f1"],
            },
        }
    return {
        "source": rel(PAPER_BENCH / "scores.json"),
        "table_scope": "VecFloorSeg end-to-end results on 39 CAD drawings and 1916 GT spaces",
        "field_note": "Table 6 Coverage is breakdown.contour_coverage after ACD; label_coverage is aggregate.coverage.",
        "rows": rows,
    }


def verify_metrics(table6: dict[str, Any]) -> None:
    for run_name, expected in EXPECTED_TABLE6.items():
        row = table6["rows"][run_name]
        actual = {
            "contour_coverage_after_acd": row["contour_coverage_after_acd"],
            "accuracy_given_covered": row["accuracy_given_covered"],
            "topology_precision": row["topology"]["precision"],
            "topology_recall": row["topology"]["recall"],
            "topology_f1": row["topology"]["f1"],
        }
        for field, expected_value in expected.items():
            if abs(actual[field] - expected_value) > 1e-15:
                raise AssertionError(f"Table 6 mismatch: {run_name} {field}: {actual[field]} != {expected_value}")


def build_bundle() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []

    copy_immutable(SELECTED / "scores.json", ALIAS, "requested_alias", records)
    copy_immutable(PAPER_BENCH / "scores.json", DEST / "benchmark_scores.json", "benchmark", records)
    copy_immutable(PAPER_BENCH / "manifest.json", DEST / "benchmark_manifest.json", "benchmark", records)
    copy_immutable(GATE / "summary.json", DEST / "vfs_gate_summary.json", "gate", records)
    copy_immutable(GATE / "gate_decision.json", DEST / "vfs_gate_decision.json", "gate", records)
    copy_immutable(GATE / "per_drawing.csv", DEST / "vfs_gate_per_drawing.csv", "gate", records)

    for adapter in ("current", "candidate"):
        for checkpoint in ("legacy", "epoch050", "epoch100", "epoch150"):
            run_dir = GATE / adapter / checkpoint
            stem = f"{adapter}_{checkpoint}"
            copied: list[str] = []
            for source_name, suffix in (("scores.json", "scores.json"), ("checkpoint.json", "checkpoint.json")):
                source = run_dir / source_name
                target = DEST / "vfs_scores" / f"{stem}_{suffix}"
                copy_immutable(source, target, "vfs_score", records)
                copied.append(rel(target))
            source_manifest = run_dir / "manifest.json"
            if source_manifest.is_file():
                target = DEST / "vfs_scores" / f"{stem}_run_manifest.json"
                copy_immutable(source_manifest, target, "vfs_score_manifest", records)
                copied.append(rel(target))
            bundle_manifest = {
                "adapter": adapter,
                "checkpoint": checkpoint,
                "source_directory": rel(run_dir),
                "copied_files": copied,
                "source_run_manifest_present": source_manifest.is_file(),
            }
            write_immutable(DEST / "vfs_scores" / f"{stem}_bundle_manifest.json", json_bytes(bundle_manifest))

    final_dirs = {
        SELECTED / "contour_VecFloorSeg": "contour",
        PAPER_BENCH / "e2e_VecFloorSeg_LLMMultiStage": "llm",
        SELECTED / "e2e_VecFloorSeg_SAGEE": "sagee",
        SELECTED / "e2e_VecFloorSeg_TextMatching": "text_matching",
    }
    for source_dir, target_dir_name in final_dirs.items():
        for source in sorted(source_dir.iterdir(), key=lambda path: path.name):
            if source.is_file() and (source.suffix == ".jsonld" or source.name.endswith("_provenance.json")):
                copy_immutable(source, DEST / "vfs_final" / target_dir_name / source.name, "final_per_drawing", records)

    inference_manifests = sorted((SELECTED / "vecfloorseg_inference").glob("*/inference_manifest.json"))
    for source in inference_manifests:
        target = DEST / "vfs_final" / "inference_manifests" / f"{source.parent.name}.json"
        copy_immutable(source, target, "inference_manifest", records)

    scores = json.loads((PAPER_BENCH / "scores.json").read_text(encoding="utf-8"))
    for run_name, run in scores["e2e_task"].items():
        if not run_name.startswith("VecFloorSeg|"):
            continue
        short = run_name.split("|", 1)[1].lower().replace("-", "_")
        confusion = {
            "source": rel(PAPER_BENCH / "scores.json"),
            "run": run_name,
            "label_space": scores["label_space"],
            "confusion_matrix": run["confusion_matrix"],
        }
        write_immutable(DEST / "vfs_final" / "confusion" / f"{short}.json", json_bytes(confusion))

    for source in sorted((OUTPUT / "viz").iterdir(), key=lambda path: path.name):
        if source.is_file() and source.suffix.lower() in {".png", ".svg", ".pdf"}:
            copy_immutable(source, DEST / "vfs_final" / "visualizations" / source.name, "benchmark_visualization", records)

    for split in ("train", "val", "test"):
        for source in sorted((CUBI / split).glob("stats_*.json")):
            timestamp = source.stem.removeprefix("stats_")
            copy_immutable(source, DEST / "vfs_cubi" / f"{split}_{timestamp}.json", "cubi_stats", records)

    log_names = (
        "vfs_train200_bs4.log",
        "vfs_resume_bs2.log",
        "vfs_resume_bs2_from99.log",
        "vfs_gate150_eval.log",
        "vfs_adapter_gate.log",
        "vfs_adapter_finalize.log",
    )
    for name in log_names:
        copy_immutable(ARCHIVE / name, DEST / "logs" / name, "training_or_gate_log", records)
    copy_immutable(CUBI / "logging.log", DEST / "logs" / "vfs_cubi_logging.log", "training_log", records)

    table6 = extract_table6(scores)
    verify_metrics(table6)
    write_immutable(DEST / "table6_metrics.json", json_bytes(table6))
    return records, table6


def build_readme(table6: dict[str, Any]) -> str:
    rows = table6["rows"]
    lines = [
        "# 论文实验结果浅层包",
        "",
        "本目录是原始实验归档的只读浅层副本。原始服务器归档、旧结果和权重均未移动或覆盖。",
        "",
        "## 正式 VecFloorSeg 选择",
        "",
        "A/B 门控胜出配置为 `candidate + legacy`。`vfs_gate_decision.json` 保存完整选择依据。",
        "",
        "## 目录",
        "",
        "- `benchmark_scores.json` / `benchmark_manifest.json`：既有统一 benchmark 总体记录。",
        "- `vfs_gate_*`：适配器 A/B 汇总、决策和逐图轮廓指标。",
        "- `vfs_scores/`：current/candidate × legacy/epoch050/epoch100/epoch150 的 8 组评分、检查点记录及 manifest。",
        "- `vfs_final/`：胜出方案的逐图 raw/final JSON-LD、SAGE-E provenance、推理 manifest、混淆矩阵摘录及已有 benchmark 可视化。",
        "- `vfs_cubi/`：CUBI train/val/test 三次统计，文件名含 split 与原时间戳。",
        "- `logs/`：初始训练、OOM 后恢复、epoch150 门控、适配器评估和 finalize 日志。",
        "- `table6_metrics.json`：Table 6 数据；LLMMultiStage 行来自 DeepSeek-V4-Flash（thinking 关闭）+ enriched 修正版复跑，其余行保留 candidate/legacy 基线。",
        "- `manifest.json`：所有源文件副本的原路径、浅层路径、大小和 SHA-256。",
        "",
        "## Table 6 字段口径",
        "",
        "`Coverage` 使用 ACD 后轮廓覆盖率 `breakdown.contour_coverage`；`Acc|cov` 使用 `breakdown.accuracy_given_covered`。`aggregate.coverage` 是成功赋予标签的比例，语义不同，保留在 JSON 中但不填作 Table 6 的 Coverage。",
        "",
        "| 方法 | Overall accuracy | Coverage | Acc|cov | Macro-F1 | Topology P/R/F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("VecFloorSeg|LLMMultiStage", "VecFloorSeg|SAGEE", "VecFloorSeg|TextMatching"):
        row = rows[name]
        topo = row["topology"]
        display_name = (
            "VecFloorSeg|LLMMultiStage (DeepSeek-V4-Flash, thinking disabled, enriched)"
            if name == "VecFloorSeg|LLMMultiStage"
            else name
        )
        lines.append(
            f"| {display_name} | {row['overall_accuracy']:.3f} | {row['contour_coverage_after_acd']:.3f} | "
            f"{row['accuracy_given_covered']:.3f} | {row['macro_f1']:.3f} | "
            f"{topo['precision']:.3f}/{topo['recall']:.3f}/{topo['f1']:.3f} |"
        )
    lines += [
        "",
        "## 权重引用（不重复复制）",
        "",
        "训练权重位于 `models/trained/VecFloorSeg/`，选定权重位于 `models/selected/VecFloorSeg/`：",
        "",
        "- `epoch050.ckpt`",
        "- `epoch100.ckpt`",
        "- `epoch150.ckpt`",
        "- `models/selected/VecFloorSeg/candidate_legacy.ckpt`（正式选择）",
        "",
        "具体大小和 SHA-256 见 `manifest.json` 的 `weight_references`。",
        "",
        "## 排除项",
        "",
        "本包未复制 `.pkl`、`.npz`、临时数据集、推理缓存和重复中间产物。`vfs_final/visualizations/` 来自现有 `output/viz` benchmark 可视化；服务器交付归档没有单独的 VecFloorSeg 图片目录。",
        "",
    ]
    return "\n".join(lines)


def weight_references() -> list[dict[str, Any]]:
    result = []
    for relative in ("epoch050.ckpt", "epoch100.ckpt", "epoch150.ckpt", "selected/candidate_legacy.ckpt"):
        path = SELECTED_WEIGHTS / Path(relative).name if relative.startswith("selected/") else WEIGHTS / relative
        require_source(path)
        result.append({"path": rel(path), "bytes": path.stat().st_size,
                       "sha256": sha256(path)})
    return result


def top_level_hashes() -> dict[str, dict[str, Any]]:
    """Hash the paper-facing top-level artefacts, excluding this inventory."""
    return {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in sorted(DEST.iterdir(), key=lambda item: item.name)
        if path.is_file() and path.name != "manifest.json"
    }


def verify_bundle(records: list[dict[str, Any]], table6: dict[str, Any]) -> dict[str, Any]:
    for record in records:
        source = ROOT / record["source"]
        if not source.exists():
            source = ROOT.parent / record["source"]
        target = ROOT / record["copy"]
        if sha256(source) != record["sha256"] or sha256(target) != record["sha256"]:
            raise AssertionError(f"Recorded hash mismatch: {record}")

    contour_counts: dict[str, int] = {}
    for adapter in ("current", "candidate"):
        for checkpoint in ("legacy", "epoch050", "epoch100", "epoch150"):
            key = f"{adapter}_{checkpoint}"
            data = json.loads((DEST / "vfs_scores" / f"{key}_scores.json").read_text(encoding="utf-8"))
            count = data["contour_task"]["VecFloorSeg"]["n_drawings"]
            if count != 39:
                raise AssertionError(f"{key} contains {count} drawings, expected 39")
            contour_counts[key] = count

    final_counts = {name: row["n_drawings"] for name, row in table6["rows"].items()}
    if any(count != 39 for count in final_counts.values()):
        raise AssertionError(f"Final end-to-end run count mismatch: {final_counts}")

    final_file_counts: dict[str, dict[str, int]] = {}
    for directory in ("contour", "llm", "sagee", "text_matching"):
        folder = DEST / "vfs_final" / directory
        raw_count = len(list(folder.glob("*_raw.jsonld")))
        final_count = len([path for path in folder.glob("*.jsonld") if not path.name.endswith("_raw.jsonld")])
        if raw_count != 39 or final_count != 39:
            raise AssertionError(
                f"Final per-drawing files for {directory}: raw={raw_count}, final={final_count}; expected 39/39"
            )
        final_file_counts[directory] = {"raw_jsonld": raw_count, "final_jsonld": final_count}
    provenance_count = len(list((DEST / "vfs_final" / "sagee").glob("*_provenance.json")))
    inference_manifest_count = len(list((DEST / "vfs_final" / "inference_manifests").glob("*.json")))
    if provenance_count != 39 or inference_manifest_count != 39:
        raise AssertionError(
            f"Per-drawing provenance mismatch: SAGE-E={provenance_count}, inference={inference_manifest_count}"
        )

    forbidden = [path for path in DEST.rglob("*") if path.is_file() and path.suffix.lower() in {".pkl", ".npz"}]
    if forbidden:
        raise AssertionError(f"Forbidden cache files copied: {forbidden}")

    paths = [ALIAS] + [path for path in DEST.rglob("*") if path.is_file()]
    depths = {rel(path): len(Path(rel(path)).parts) for path in paths}
    max_depth = max(depths.values())
    if max_depth > 7:
        offenders = {path: depth for path, depth in depths.items() if depth > 7}
        raise AssertionError(f"Paths exceed seven levels: {offenders}")

    return {
        "copied_source_files": len(records),
        "bundle_files_before_manifest": len(paths),
        "max_repo_relative_path_depth": max_depth,
        "contour_score_drawings": contour_counts,
        "final_e2e_drawings": final_counts,
        "final_per_drawing_files": final_file_counts,
        "sagee_provenance_files": provenance_count,
        "inference_manifest_files": inference_manifest_count,
        "legacy_alias_sha256": sha256(ALIAS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="verify an existing bundle without copying")
    args = parser.parse_args()

    if args.verify_only:
        manifest = json.loads((DEST / "manifest.json").read_text(encoding="utf-8"))
        table6 = json.loads((DEST / "table6_metrics.json").read_text(encoding="utf-8"))
        verify_metrics(table6)
        if manifest.get("top_level_files") != top_level_hashes():
            raise AssertionError("paper-results top-level hash inventory differs")
        report = verify_bundle(manifest["files"], table6)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return

    records, table6 = build_bundle()
    readme = build_readme(table6).encode("utf-8")
    write_immutable(DEST / "README.md", readme)
    weights = weight_references()
    preliminary = verify_bundle(records, table6)
    manifest_validation = {
        key: preliminary[key]
        for key in (
            "copied_source_files",
            "bundle_files_before_manifest",
            "max_repo_relative_path_depth",
            "contour_score_drawings",
            "final_e2e_drawings",
            "legacy_alias_sha256",
        )
    }
    if (DEST / "manifest.json").is_file():
        manifest_validation["bundle_files_before_manifest"] -= 1
    manifest = {
        "bundle_version": 1,
        "policy": "managed shallow copies; source archives retained; selected paper outputs are reproducibly refreshed",
        "source_archive": rel(ARCHIVE),
        "selected_configuration": {"adapter": "candidate", "checkpoint": "legacy"},
        "files": sorted(records, key=lambda record: record["copy"]),
        "top_level_files": top_level_hashes(),
        "weight_references": weights,
        "validation": manifest_validation,
    }
    write_immutable(DEST / "manifest.json", json_bytes(manifest))
    final_report = verify_bundle(records, table6)
    final_report["manifest_sha256"] = sha256(DEST / "manifest.json")
    final_report["table6_sha256"] = sha256(DEST / "table6_metrics.json")
    print(json.dumps(final_report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
