"""Batch runner for the direct PDF/PNG/SVG -> JSON-LD VLM baseline."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import openai

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config.config import Settings  # noqa: E402
from src.vlm.direct import DirectVLMGraphGenerator  # noqa: E402

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".svg"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run direct VLM -> JSON-LD baseline")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="One PDF/PNG/JPEG/WebP/SVG file")
    source.add_argument("--input-dir", help="Directory processed non-recursively")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default="src/config/settings.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--dataset-version", choices=["v1", "v2", "v3"], default="v1")
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent API calls (default: 1)")
    parser.add_argument("--timeout", type=float, default=300.0,
                        help="Per-request timeout in seconds (default: 300)")
    parser.add_argument("--max-retries", type=int, default=1,
                        help="OpenAI client retries per request (default: 1)")
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="Case-insensitive filename prefixes to exclude")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    settings = Settings(config_file=args.config)
    if not settings.llm_api_key:
        raise SystemExit("CAD2GRAPH_LLM_API_KEY is required for the VLM baseline")
    model = (args.model
             or os.environ.get("CAD2GRAPH_VLM_MODEL")
             or settings.llm_model)
    client = openai.Client(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )
    generator = DirectVLMGraphGenerator(
        llm_client=client,
        llm_model=model,
        dataset_version=args.dataset_version,
        strict=True,
    )
    inputs = ([Path(args.input)] if args.input else
              sorted(p for p in Path(args.input_dir).iterdir()
                     if p.is_file() and p.suffix.lower() in SUPPORTED))
    prefixes = tuple(value.lower() for value in args.exclude)
    inputs = [path for path in inputs
              if not any(path.stem.lower().startswith(prefix) for prefix in prefixes)]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt_hash = hashlib.sha256(generator.prompt.encode("utf-8")).hexdigest()
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    def write_json(path, value):
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    def run_one(input_path: Path) -> dict:
        output_path = output_dir / (input_path.stem + ".jsonld")
        checkpoint_path = checkpoint_dir / (input_path.stem + ".json")
        signature = {"input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
                     "model": model, "prompt_sha256": prompt_hash,
                     "dataset_version": args.dataset_version}
        if output_path.exists() and not args.force:
            try:
                cached = json.loads(output_path.read_text(encoding="utf-8"))
                checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                if (cached.get("@graph") and all(checkpoint.get(k) == v for k, v in signature.items())
                        and checkpoint.get("output_sha256") == hashlib.sha256(output_path.read_bytes()).hexdigest()):
                    return {"input": str(input_path), "output": str(output_path),
                            "status": "skipped", "seconds": 0.0,
                            "spaces": len(cached["@graph"])}
            except (ValueError, OSError, AttributeError):
                pass
        started = time.perf_counter()
        try:
            result = generator.generate(input_path)
            count = len(result.get("@graph", []))
            if not count:
                raise ValueError("VLM returned no valid spaces")
            write_json(output_path, result)
            write_json(checkpoint_path, dict(signature,
                output_sha256=hashlib.sha256(output_path.read_bytes()).hexdigest()))
            return {"input": str(input_path), "output": str(output_path),
                    "status": "ok" if count else "empty",
                    "spaces": count,
                    "seconds": round(time.perf_counter() - started, 3)}
        except Exception as exc:  # noqa: BLE001
            return {"input": str(input_path), "output": str(output_path),
                    "status": "error", "error": "%s: %s" % (type(exc).__name__, exc),
                    "seconds": round(time.perf_counter() - started, 3)}

    results = []
    workers = max(1, int(args.workers))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, path): path for path in inputs}
        for index, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            row = future.result()
            results.append(row)
            with (output_dir / "drawing_events.jsonl").open("a", encoding="utf-8") as events:
                events.write(json.dumps(dict(row, recorded_at=datetime.now().isoformat()), ensure_ascii=False) + "\n")
            write_json(output_dir / "progress.json", {
                "model": model, "dataset_version": args.dataset_version,
                "total": len(inputs), "finished": len(results),
                "ok": sum(r["status"] == "ok" for r in results),
                "skipped": sum(r["status"] == "skipped" for r in results),
                "failed": sum(r["status"] in {"error", "empty"} for r in results),
                "updated_at": datetime.now().isoformat(), "last_item": row})
            print("[%d/%d] %-7s %s (%.2fs)" % (
                index, len(inputs), row["status"], Path(row["input"]).name,
                row.get("seconds", 0.0)), flush=True)

    from src.vlm.direct import SYSTEM_PROMPT  # noqa: E402
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "provider_base_url": str(settings.llm_base_url),
        "model": model,
        "dataset_version": args.dataset_version,
        "temperature": 0.0,
        "max_tokens": 16384,
        "enable_thinking": False if str(model).lower().startswith("qwen") else None,
        "workers": workers,
        "timeout_seconds": args.timeout,
        "prompt_sha256": hashlib.sha256(
            (SYSTEM_PROMPT + "\n" + generator.prompt).encode("utf-8")
        ).hexdigest(),
        "excluded_prefixes": list(args.exclude),
        "items": sorted(results, key=lambda row: row["input"]),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    failed = sum(row["status"] in {"error", "empty"} for row in results)
    print("Completed: %d total, %d failed/empty; manifest: %s" % (
        len(results), failed, output_dir / "manifest.json"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
