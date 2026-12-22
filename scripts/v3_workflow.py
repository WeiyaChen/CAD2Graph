"""V3 preparation entry point; delegates to the shared versioned workflow."""
import os
import runpy
from pathlib import Path

os.environ['CAD2GRAPH_DATASET_VERSION'] = 'v3'
runpy.run_path(str(Path(__file__).with_name('v2_workflow.py')), run_name='__main__')
