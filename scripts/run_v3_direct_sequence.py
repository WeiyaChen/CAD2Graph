"""Run the resumable Direct VLM baseline on dataset v3."""
import os
from pathlib import Path
import runpy

os.environ['CAD2GRAPH_DATASET_VERSION'] = 'v3'
runpy.run_path(str(Path(__file__).with_name('run_v2_direct_sequence.py')), run_name='__main__')
