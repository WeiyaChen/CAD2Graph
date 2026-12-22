"""Assemble the paper benchmark with a uniform DeepSeek-V4-Flash LLM.

The expensive LLM replacements can be produced in a small server-side
benchmark directory.  This script combines those runs with the unchanged
non-LLM baseline and the separately audited corrected VecFloorSeg run without
mutating any source directory.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_REPLACEMENTS = (
    "type_LLMMultiStage",
    "e2e_RGP_LLMMultiStage",
    "e2e_CDT_LLMMultiStage",
    "ablation_acd_off_RGP_LLMMultiStage",
    "ablation_acd_off_CDT_LLMMultiStage",
)
VFS_REPLACEMENT = "e2e_VecFloorSeg_LLMMultiStage"
VFS_BASELINE_DIRS = (
    "contour_VecFloorSeg",
    "e2e_VecFloorSeg_SAGEE",
    "e2e_VecFloorSeg_TextMatching",
    "vecfloorseg_inference",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def copy_directory(source: Path, target: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(source)

    def link_or_copy(src: str, dst: str) -> str:
        try:
            os.link(src, dst)
            return dst
        except OSError:
            return shutil.copy2(src, dst)

    shutil.copytree(source, target, copy_function=link_or_copy)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "output" / "bench")
    parser.add_argument("--required-runs", type=Path, required=True)
    parser.add_argument(
        "--vecfloorseg-run",
        type=Path,
        default=ROOT / "output" / "bench_topology_enriched_vfs_corrected_deepseek_v4_flash",
    )
    parser.add_argument(
        "--vecfloorseg-baseline",
        type=Path,
        default=(
            ROOT
            / "output/server_archives/vfs_delivery_20260923/vfs_eval/adapter_gate_20260923"
            / "candidate/legacy"
        ),
    )
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "bench_v4flash")
    args = parser.parse_args()

    baseline = args.baseline.resolve()
    required = args.required_runs.resolve()
    vecfloorseg = args.vecfloorseg_run.resolve()
    vfs_baseline = args.vecfloorseg_baseline.resolve()
    destination = args.output.resolve()
    if destination.exists():
        raise RuntimeError(f"Refusing to overwrite existing destination: {destination}")

    base_manifest_path = baseline / "manifest.json"
    required_manifest_path = required / "manifest.json"
    vfs_manifest_path = vecfloorseg / "manifest.json"
    vfs_baseline_manifest_path = vfs_baseline / "manifest.json"
    base_manifest = load(base_manifest_path)
    required_manifest = load(required_manifest_path)
    vfs_manifest = load(vfs_manifest_path)
    vfs_baseline_manifest = load(vfs_baseline_manifest_path)

    destination.mkdir(parents=True)
    excluded = set(REQUIRED_REPLACEMENTS) | {VFS_REPLACEMENT} | set(VFS_BASELINE_DIRS)
    for child in sorted(baseline.iterdir(), key=lambda path: path.name):
        if child.is_dir() and child.name not in excluded:
            copy_directory(child, destination / child.name)
    for name in REQUIRED_REPLACEMENTS:
        copy_directory(required / name, destination / name)
    for name in VFS_BASELINE_DIRS:
        copy_directory(vfs_baseline / name, destination / name)
    copy_directory(vecfloorseg / VFS_REPLACEMENT, destination / VFS_REPLACEMENT)

    manifest = base_manifest
    for field in (
        "benchmark_keys",
        "excluded_prefixes",
        "llm_model_required",
        "llm_model_configured",
        "llm_topology_context",
        "llm_max_tokens",
        "llm_reasoning_effort",
        "llm_prompt_sha256",
    ):
        manifest[field] = required_manifest[field]
    manifest["canonical_bench_dir"] = required_manifest["canonical_bench_dir"]
    manifest["llm_thinking"] = "disabled"
    manifest["canonical_bench_dirs"] = {
        "RGP": required_manifest["canonical_bench_dir"],
        "CDT": required_manifest["canonical_bench_dir"],
        "VecFloorSeg": vfs_manifest["canonical_bench_dir"],
    }
    manifest["assembled_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    manifest["assembly_sources"] = {
        "baseline_manifest_sha256": sha256(base_manifest_path),
        "required_runs_manifest_sha256": sha256(required_manifest_path),
        "vecfloorseg_manifest_sha256": sha256(vfs_manifest_path),
        "vecfloorseg_baseline_manifest_sha256": sha256(vfs_baseline_manifest_path),
    }

    for name in REQUIRED_REPLACEMENTS:
        record = dict(required_manifest["runs"][name])
        record.setdefault("returncode", 0)
        record.setdefault("n_produced", record.get("n_bench_covered"))
        if name.startswith("e2e_"):
            record["canonical_bench_dir"] = required_manifest["canonical_bench_dir"]
        record["output_dir"] = str((destination / name).relative_to(ROOT))
        manifest["runs"][name] = record

    vfs_record = dict(vfs_manifest["runs"][VFS_REPLACEMENT])
    vfs_record["canonical_bench_dir"] = vfs_manifest["canonical_bench_dir"]
    vfs_record["output_dir"] = str((destination / VFS_REPLACEMENT).relative_to(ROOT))
    manifest["runs"][VFS_REPLACEMENT] = vfs_record
    for name in VFS_BASELINE_DIRS:
        if name == "vecfloorseg_inference":
            continue
        record = dict(vfs_baseline_manifest["runs"][name])
        record["output_dir"] = str((destination / name).relative_to(ROOT))
        manifest["runs"][name] = record

    for name, record in manifest["runs"].items():
        if (destination / name).is_dir():
            record["output_dir"] = str((destination / name).relative_to(ROOT))
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for log_name in ("run.log",):
        source = required / log_name
        if source.is_file():
            shutil.copy2(source, destination / f"server_{log_name}")
    print(f"assembled benchmark at {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
