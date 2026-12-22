"""Strict audit for the uniform DeepSeek-V4-Flash paper benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL = "DeepSeek-V4-Flash"
LLM_RUNS = (
    "type_LLMMultiStage",
    "e2e_RGP_LLMMultiStage",
    "e2e_CDT_LLMMultiStage",
    "e2e_VecFloorSeg_LLMMultiStage",
)
ACD_RUNS = (
    "ablation_acd_off_RGP_LLMMultiStage",
    "ablation_acd_off_CDT_LLMMultiStage",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def final_count(directory: Path) -> int:
    return len(
        [
            path
            for path in directory.glob("*.jsonld")
            if not path.name.endswith(("_raw.jsonld", "_pre_acd.jsonld"))
        ]
    )


def hashes(directory: Path, pattern: str) -> dict[str, str]:
    return {path.name: sha256(path) for path in sorted(directory.glob(pattern))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    bench = args.bench_dir.resolve()
    manifest = json.loads((bench / "manifest.json").read_text(encoding="utf-8"))
    prompt_hash = sha256(ROOT / "prompt" / "prompt_config.txt")
    checks: dict[str, bool] = {
        "benchmark_keys_39": len(manifest.get("benchmark_keys", [])) == 39,
        "model_required": manifest.get("llm_model_required") == args.model,
        "model_configured": manifest.get("llm_model_configured") == args.model,
        "topology_enriched": manifest.get("llm_topology_context") == "enriched",
        "max_tokens_4096": manifest.get("llm_max_tokens") == 4096,
        "thinking_disabled": (
            manifest.get("llm_reasoning_effort") is None
            and manifest.get("llm_thinking") == "disabled"
        ),
        "prompt_hash": manifest.get("llm_prompt_sha256") == prompt_hash,
    }

    runs = manifest.get("runs", {})
    for name in LLM_RUNS + ACD_RUNS:
        record = runs.get(name, {})
        directory = bench / name
        checks[f"{name}:coverage"] = (
            record.get("n_bench_covered") == record.get("n_bench") == 39
            and final_count(directory) == 39
        )
        checks[f"{name}:returncode"] = record.get("returncode", 0) == 0
        checks[f"{name}:topology"] = record.get("topology_context_mode") == "enriched"
    for name in LLM_RUNS:
        checks[f"{name}:prompt"] = runs[name].get("prompt_sha256") == prompt_hash

    raw_audit: dict[str, dict[str, object]] = {}
    for contour in ("RGP", "CDT", "VecFloorSeg"):
        name = f"e2e_{contour}_LLMMultiStage"
        canonical_text = runs[name].get("canonical_bench_dir")
        canonical_root = (ROOT / canonical_text).resolve()
        source = hashes(canonical_root / f"contour_{contour}", "*_raw.jsonld")
        target = hashes(bench / name, "*_raw.jsonld")
        raw_audit[contour] = {
            "canonical_bench_dir": Path(canonical_text).as_posix(),
            "source_count": len(source),
            "target_count": len(target),
            "mismatches": sorted(
                filename for filename in set(source) | set(target)
                if source.get(filename) != target.get(filename)
            ),
        }
        checks[f"{contour}:canonical_hashes_39"] = len(
            runs[name].get("canonical_raw_sha256", {})
        ) == 39
        checks[f"{contour}:raw_byte_identical"] = source == target and len(source) == 39

    pre_acd_audit: dict[str, dict[str, object]] = {}
    for contour in ("RGP", "CDT"):
        on_name = f"e2e_{contour}_LLMMultiStage"
        off_name = f"ablation_acd_off_{contour}_LLMMultiStage"
        on = hashes(bench / on_name, "*_pre_acd.jsonld")
        off = hashes(bench / off_name, "*_pre_acd.jsonld")
        mismatches = sorted(
            filename for filename in set(on) | set(off)
            if on.get(filename) != off.get(filename)
        )
        pre_acd_audit[contour] = {
            "on_count": len(on),
            "off_count": len(off),
            "mismatches": mismatches,
        }
        checks[f"{contour}:pre_acd_byte_identical"] = on == off and len(on) == 39
        checks[f"{contour}:manifest_pre_acd_hashes_39"] = (
            len(runs[on_name].get("paired_pre_acd_sha256", {})) == 39
            and runs[on_name].get("paired_pre_acd_sha256")
            == runs[off_name].get("paired_pre_acd_sha256")
        )

    payload = {
        "bench_dir": bench.relative_to(ROOT).as_posix(),
        "model": args.model,
        "prompt_sha256": prompt_hash,
        "checks": checks,
        "raw_audit": raw_audit,
        "pre_acd_audit": pre_acd_audit,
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
