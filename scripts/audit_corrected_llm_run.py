"""Audit a corrected VecFloorSeg + LLMMultiStage benchmark run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = "e2e_VecFloorSeg_LLMMultiStage"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-dir", required=True, type=Path)
    parser.add_argument("--canonical-bench-dir", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    bench_dir = args.bench_dir.resolve()
    canonical_dir = args.canonical_bench_dir.resolve()
    manifest = json.loads((bench_dir / "manifest.json").read_text(encoding="utf-8"))
    run = manifest["runs"][RUN_NAME]
    prompt_hash = sha256(ROOT / "prompt" / "prompt_config.txt")
    expected_canonical = canonical_dir.relative_to(ROOT).as_posix()
    actual_canonical = Path(manifest["canonical_bench_dir"]).as_posix()
    canonical_raw = canonical_dir / "contour_VecFloorSeg"
    run_dir = bench_dir / RUN_NAME

    keys = manifest.get("benchmark_keys", [])
    mismatches: list[str] = []
    missing: list[str] = []
    for source in sorted(canonical_raw.glob("*_raw.jsonld")):
        target = run_dir / source.name
        if not target.is_file():
            missing.append(source.name)
        elif sha256(source) != sha256(target):
            mismatches.append(source.name)

    checks = {
        "benchmark_keys_39": len(keys) == 39,
        "returncode_zero": run.get("returncode") == 0,
        "coverage_39_of_39": run.get("n_bench_covered") == run.get("n_bench") == 39,
        "no_missing": run.get("missing") == [],
        "model_required": manifest.get("llm_model_required") == args.model,
        "model_configured": manifest.get("llm_model_configured") == args.model,
        "topology_enriched": (
            manifest.get("llm_topology_context") == "enriched"
            and run.get("topology_context_mode") == "enriched"
        ),
        "prompt_hash": (
            manifest.get("llm_prompt_sha256") == prompt_hash
            and run.get("prompt_sha256") == prompt_hash
        ),
        "canonical_directory": actual_canonical == expected_canonical,
        "canonical_manifest_hashes_39": len(run.get("canonical_raw_sha256", {})) == 39,
        "raw_files_39": len(list(run_dir.glob("*_raw.jsonld"))) == 39,
        "raw_sha256_match": not missing and not mismatches,
    }
    payload = {
        "bench_dir": bench_dir.relative_to(ROOT).as_posix(),
        "model": args.model,
        "prompt_sha256": prompt_hash,
        "canonical_bench_dir": expected_canonical,
        "raw_files_checked": 39,
        "missing_raw_files": missing,
        "raw_sha256_mismatches": mismatches,
        "checks": checks,
        "passed": all(checks.values()),
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
