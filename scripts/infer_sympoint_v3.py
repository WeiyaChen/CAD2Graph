"""Run SymPointV2 inference for the isolated CAD dataset v3 inputs."""
import os
from pathlib import Path
import runpy

os.environ['CAD2GRAPH_DATASET_VERSION'] = 'v3'
runpy.run_path(str(Path(__file__).with_name('infer_sympoint_v2.py')), run_name='__main__')
