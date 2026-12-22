import argparse
import os
import sys
from pathlib import Path

import openai

# 引入配置与引擎
from src.config.config import Settings
from src.processor import process_single_drawing, process_directory


def parse_args():
    parser = argparse.ArgumentParser(description="CAD2Graph - Main Entry")
    parser.add_argument("--config", default=os.environ.get('CAD2GRAPH_CONFIG', "src/config/settings.yaml"), help="Path to config file")
    parser.add_argument("--mode", choices=["SINGLE", "BATCH"], default=None, help="Run mode: SINGLE or BATCH")
    parser.add_argument("--target-dir", default=None, help="Input SVG directory name")
    parser.add_argument("--target-file", default=None, help="Single SVG file name or path")
    parser.add_argument("--output-dir", default=None, help="Output directory for results")
    parser.add_argument("--contour-algo", default=None,
                        help="Spatial contour extraction algorithm (default: settings.yaml)")
    parser.add_argument("--classifier-algo", default=None,
                        help="Space type recognition algorithm (default: settings.yaml)")
    parser.add_argument("--llm-topology-context", choices=["weak", "enriched"],
                        default=None,
                        help="LLMMultiStage stage-3 topology context (default: configuration)")
    parser.add_argument("--raw-input", default=None,
                        help="Reuse an existing pre-enrichment JSON-LD contour graph")
    parser.add_argument("--acd-mode", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--acd-ablation-output-dir", default=None,
                        help="Write paired ACD-off output from the same pre-ACD graph")
    parser.add_argument('--whole-floor', action='store_true',
                        help='Recover the whole floor and relink components after classification')
    parser.add_argument('--whole-floor-inputs', type=Path,
                        help='Optional upstream-only directory for offline whole-floor replay')
    args, _ = parser.parse_known_args()
    if args.whole_floor_inputs and (not args.whole_floor or args.raw_input or args.acd_ablation_output_dir or args.acd_mode != 'auto'):
        parser.error('Offline inputs require --whole-floor without an ACD override or raw graph')
    if args.whole_floor and args.acd_ablation_output_dir:
        parser.error('Paired CSS ablations use the original pipeline, without --whole-floor')

    settings = Settings(config_file=args.config)
    parser.set_defaults(
        mode=args.mode or settings.run_mode,
        target_dir=args.target_dir or settings.runtime_target_dir,
        target_file=args.target_file or settings.runtime_target_file,
        output_dir=args.output_dir or str(settings.runtime_output_dir),
        contour_algo=args.contour_algo or settings.spatial_contour_algorithm,
        classifier_algo=args.classifier_algo or settings.spatial_classifier_algorithm,
    )
    return parser.parse_args()


def setup_llm_client(settings_obj):
    """Initialize the LLM client."""
    llm_client = None
    api_key = settings_obj.llm_api_key
    base_url = settings_obj.llm_base_url
    if api_key:
        try:
            llm_client = openai.Client(
                api_key=api_key,
                base_url=base_url,
                timeout=300.0,
                max_retries=1,
            )
            print("LLM client initialized successfully!")
        except Exception as e:
            print(f"LLM client initialization failed: {e}, falling back to sandbox mode.")
    else:
        print("No LLM API Key configured, using sandbox fallback mode.")
    return llm_client


def main():
    args = parse_args()
    settings = Settings(config_file=args.config)
    run_mode = args.mode.upper()

    target_file = settings.resolve_runtime_target_path(target_dir=args.target_dir, target_file=args.target_file)
    target_dir = settings.resolve_runtime_input_dir(target_dir=args.target_dir)
    output_json_dir = Path(args.output_dir) if args.output_dir else settings.runtime_output_dir

    output_json_dir.mkdir(parents=True, exist_ok=True)

    llm_client = None if args.whole_floor_inputs else setup_llm_client(settings)

    if run_mode == "SINGLE":
        if not target_file.exists():
            print(f"ERROR: Target file not found '{target_file}'")
            sys.exit(1)
        print(f"Starting single-drawing parsing: {target_file}")
        status = process_single_drawing(
            str(target_file), output_json_dir, llm_client,
            contour_algorithm=args.contour_algo,
            classifier_algorithm=args.classifier_algo,
            llm_topology_context=args.llm_topology_context,
            raw_input=args.raw_input,
            whole_floor=args.whole_floor, whole_floor_inputs=args.whole_floor_inputs,
            acd_mode=args.acd_mode,
            acd_ablation_output_dir=args.acd_ablation_output_dir,
        )
        if status != "PASSED":
            sys.exit(1)

    elif run_mode == "BATCH":
        if not target_dir.exists() or not target_dir.is_dir():
            print(f"ERROR: Invalid or missing target directory '{target_dir}'")
            sys.exit(1)
        print(f"Starting batch parsing for directory: {target_dir}")
        ok = process_directory(
            str(target_dir), output_json_dir, llm_client,
            contour_algorithm=args.contour_algo,
            classifier_algorithm=args.classifier_algo,
            llm_topology_context=args.llm_topology_context,
            acd_mode=args.acd_mode,
            whole_floor=args.whole_floor, whole_floor_inputs=args.whole_floor_inputs,
        )
        if not ok:
            sys.exit(1)

    else:
        print(f"🛑 ERROR: Unknown run mode '{run_mode}'. Check RUN_MODE configuration.")


if __name__ == "__main__":
    main()
