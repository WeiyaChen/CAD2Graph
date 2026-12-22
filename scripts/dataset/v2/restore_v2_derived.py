"""Restore v2 raw/annotated derivatives from immutable converted DXFs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys as _layout_sys
_layout_sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.dataset.layout import DATA_ROOT, PROJECT_ROOT, WORKSPACE_ROOT, resolve_source
import json

from finalize_dataset import ROOT, build_pair, load


if __name__ == "__main__":
    manifest = load(ROOT / "metadata/manifest.json")
    results = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for index, result in enumerate(pool.map(build_pair, manifest), 1):
            results.append(result)
            if index % 20 == 0 or result["status"] != "ok":
                print(f"Restore {index}/{len(manifest)}: {result['status']}", flush=True)
    report = {
        "purpose": "Restore pre-cleanup v2 derivatives from immutable converted DXFs.",
        "drawings": len(results),
        "ok": sum(item["status"] == "ok" for item in results),
        "failed": [item["drawing_id"] for item in results if item["status"] != "ok"],
        "results": results,
    }
    (ROOT / "reports/restoration_after_aborted_cleanup.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if report["failed"]:
        raise SystemExit(1)
