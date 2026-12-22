"""Validate and report the paired weak/enriched semantic-topology experiment."""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path


TARGET_CLASSES = ("Corridor", "ElevatorShaft", "Stairwell")
LLM_RUNS = (
    "type_LLMMultiStage",
    "e2e_CDT_LLMMultiStage",
    "e2e_RGP_LLMMultiStage",
    "e2e_VecFloorSeg_LLMMultiStage",
)
ACD_RUNS = (
    "ablation_acd_off_CDT_LLMMultiStage",
    "ablation_acd_off_RGP_LLMMultiStage",
)


def load(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def require_run(manifest: dict, name: str, mode: str, expected: int) -> dict:
    run = manifest.get("runs", {}).get(name)
    if not run:
        raise RuntimeError(f"missing manifest run: {name}")
    if run.get("topology_context_mode") != mode:
        raise RuntimeError(f"{name}: expected topology mode {mode!r}")
    if run.get("n_bench_covered") != expected:
        raise RuntimeError(f"{name}: coverage is not {expected}/{expected}")
    return run


def validate_manifests(weak: dict, enriched: dict, expected: int) -> None:
    require_run(weak, "type_LLMMultiStage", "weak", expected)
    for name in LLM_RUNS:
        run = require_run(enriched, name, "enriched", expected)
        if name.startswith("e2e_") and len(run.get("canonical_raw_sha256", {})) != expected:
            raise RuntimeError(f"{name}: canonical raw provenance is incomplete")
    for name in ACD_RUNS:
        run = require_run(enriched, name, "enriched", expected)
        hashes = run.get("paired_pre_acd_sha256", {})
        if len(hashes) != expected:
            raise RuntimeError(f"{name}: paired pre-ACD hashes are incomplete")


def metric_rows(weak_scores: dict, enriched_scores: dict) -> list[dict]:
    weak = weak_scores["type_task"]["LLMMultiStage"]["aggregate"]
    enriched = enriched_scores["type_task"]["LLMMultiStage"]["aggregate"]
    rows = []
    for metric in ("accuracy", "coverage", "macro_f1", "weighted_f1"):
        rows.append({
            "metric": metric,
            "weak": weak[metric],
            "enriched": enriched[metric],
            "delta": enriched[metric] - weak[metric],
        })
    classes = enriched_scores["label_space"]["classes"]
    if classes != weak_scores["label_space"]["classes"]:
        raise RuntimeError("weak/enriched label spaces differ")
    for name in TARGET_CLASSES:
        if name not in classes:
            continue
        index = classes.index(name)
        weak_f1 = weak["f1_by_class"][index]
        enriched_f1 = enriched["f1_by_class"][index]
        rows.append({
            "metric": f"f1:{name}",
            "weak": weak_f1,
            "enriched": enriched_f1,
            "delta": enriched_f1 - weak_f1,
        })
    return rows


def per_class_rows(scores: dict) -> list[dict]:
    classes = scores["label_space"]["classes"]
    matrix = scores["type_task"]["LLMMultiStage"]["confusion_matrix"]
    rows = []
    for index, name in enumerate(classes):
        tp = matrix[index][index]
        support = sum(matrix[index])
        predicted = sum(row[index] for row in matrix)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        rows.append({
            "class": name, "support": support,
            "precision": precision, "recall": recall, "f1": f1,
        })
    return rows


def markdown(rows: list[dict], weak_classes: list[dict],
             enriched_classes: list[dict]) -> str:
    lines = [
        "# Semantic-topology context ablation",
        "",
        "GT contours; identical model and prompt; weak versus enriched context.",
        "",
        "| Metric | Weak | Enriched | Delta |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(
        f"| {row['metric']} | {row['weak']:.4f} | {row['enriched']:.4f} | {row['delta']:+.4f} |"
        for row in rows
    )
    lines.extend([
        "",
        "| Class | Support | Weak P/R/F1 | Enriched P/R/F1 | F1 delta |",
        "|---|---:|---:|---:|---:|",
    ])
    for weak, enriched in zip(weak_classes, enriched_classes):
        if weak["class"] != enriched["class"] or weak["support"] != enriched["support"]:
            raise RuntimeError("weak/enriched per-class rows are not aligned")
        lines.append(
            "| {class_name} | {support} | {wp:.3f}/{wr:.3f}/{wf:.3f} | "
            "{ep:.3f}/{er:.3f}/{ef:.3f} | {delta:+.3f} |".format(
                class_name=weak["class"], support=weak["support"],
                wp=weak["precision"], wr=weak["recall"], wf=weak["f1"],
                ep=enriched["precision"], er=enriched["recall"],
                ef=enriched["f1"], delta=enriched["f1"] - weak["f1"],
            )
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weak-dir", type=Path, required=True)
    parser.add_argument("--enriched-dir", type=Path, required=True)
    parser.add_argument("--expected-drawings", type=int, default=39)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    weak_manifest = load(args.weak_dir / "manifest.json")
    enriched_manifest = load(args.enriched_dir / "manifest.json")
    validate_manifests(weak_manifest, enriched_manifest, args.expected_drawings)
    weak_scores = load(args.weak_dir / "scores.json")
    enriched_scores = load(args.enriched_dir / "scores.json")
    rows = metric_rows(weak_scores, enriched_scores)
    weak_classes = per_class_rows(weak_scores)
    enriched_classes = per_class_rows(enriched_scores)
    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "weak_dir": str(args.weak_dir),
        "enriched_dir": str(args.enriched_dir),
        "model": enriched_manifest.get("llm_model_configured"),
        "prompt_sha256": enriched_manifest.get("llm_prompt_sha256"),
        "rows": rows,
        "per_class": {"weak": weak_classes, "enriched": enriched_classes},
    }
    if weak_manifest.get("llm_model_configured") != payload["model"]:
        raise RuntimeError("weak/enriched models differ")
    if weak_manifest.get("llm_prompt_sha256") != payload["prompt_sha256"]:
        raise RuntimeError("weak/enriched prompts differ")
    for field in ("llm_max_tokens", "llm_reasoning_effort"):
        if weak_manifest.get(field) != enriched_manifest.get(field):
            raise RuntimeError(f"weak/enriched {field} differs")

    out_json = args.out_json or args.enriched_dir / "topology_ablation.json"
    out_md = args.out_md or args.enriched_dir / "topology_ablation.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(markdown(rows, weak_classes, enriched_classes), encoding="utf-8")
    print(f"validated paired experiment; wrote {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
