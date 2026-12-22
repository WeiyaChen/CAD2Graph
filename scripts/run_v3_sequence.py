"""V3 experiment entry point; delegates to the shared versioned sequence."""
import os
import runpy
from pathlib import Path

os.environ['CAD2GRAPH_DATASET_VERSION'] = 'v3'
runpy.run_path(str(Path(__file__).with_name('run_v2_sequence.py')), run_name='__main__')
