# VLM baseline protocol

## Why this baseline exists

The proposed pipeline reconstructs geometry and topology from information-poor 2D CAD
drawings. A richer BIM/IFC model can already carry explicit spaces, elements and relations,
but large real-world archives contain only CAD drawings or exported PDF/PNG/SVG files.
The research question is therefore whether a structured CAD pipeline can recover a more
accurate and valid spatial graph than a general-purpose VLM from the same limited evidence.

The repository already contains task-specific baselines (`VecFloorSeg`, `SAGEE`, and
`TextMatching`). It previously had no VLM that directly generated the target JSON-LD.

## Three comparisons

1. **Task 1 — `VLMContour`**: source drawing to normalized room polygons. Compare with
   `CDT`, `RGP`, and `VecFloorSeg` using count ratio, coverage, one-to-one rate, mIoU and
   area MAE. Classification is fixed to `NoOp`.
2. **Task 2 — `VLMClassifier`**: source drawing plus a fixed contour-ID overlay to one type
   per space. Compare with `LLMMultiStage`, `SAGEE`, and `TextMatching` on the same GT
   contours using accuracy, coverage, macro-F1 and weighted-F1.
3. **Direct — `VLMDirect`**: PDF/PNG/SVG directly to canonical BOT/GeoSPARQL JSON-LD.
   Compare the same final space geometry and type metrics plus adjacency-edge
   precision/recall/F1 after geometric alignment to GT.

This separation prevents an end-to-end number from hiding where the difference comes from.

## Reproducibility requirements

- Record provider, exact model name, model revision/date, prompt hash and temperature.
- Use the same 39-drawing test set and the same label folding as existing methods.
- Run repeated trials for non-deterministic VLMs and report mean and standard deviation.
- Count invalid JSON, missing spaces and abstentions as failures rather than silently retrying.
- Report API cost, latency and the fraction of schema-valid outputs.
- SVG benchmark inputs are mapped back to drawing coordinates using `viewBox` and `scale`.
  Arbitrary raster/PDF inputs remain normalized unless a calibrated transform is available.

## Commands

```bash
# Stage baselines
python -m src.main --mode BATCH --contour-algo VLMContour --classifier-algo NoOp \
  --output-dir output/bench/contour_VLMContour
python -m src.main --mode BATCH --contour-algo GT --classifier-algo VLMClassifier \
  --output-dir output/bench/type_VLMClassifier

# Direct baseline
python scripts/run_vlm_direct.py --input-dir input_data/svg \
  --output-dir output/bench/direct_VLMDirect

# Shared evaluator
python scripts/evaluate_benchmark.py --out-json output/bench/scores.json
```
