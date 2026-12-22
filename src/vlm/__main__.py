"""CLI for the end-to-end VLM baseline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import openai

from src.config.config import Settings
from .direct import DirectVLMGraphGenerator


def main() -> int:
    parser = argparse.ArgumentParser(description="Direct VLM floor plan -> JSON-LD baseline")
    parser.add_argument("--input", required=True, help="PDF/PNG/JPEG/WebP/SVG drawing")
    parser.add_argument("--output", required=True, help="Output JSON-LD path")
    parser.add_argument("--config", default="src/config/settings.yaml")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    settings = Settings(config_file=args.config)
    if not settings.llm_api_key:
        raise SystemExit("CAD2GRAPH_LLM_API_KEY is required for the VLM baseline")
    client = openai.Client(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
    generator = DirectVLMGraphGenerator(
        llm_client=client,
        llm_model=(args.model
                   or os.environ.get("CAD2GRAPH_VLM_MODEL")
                   or settings.llm_model),
    )
    result = generator.generate(args.input)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VLM JSON-LD saved to: %s" % output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
