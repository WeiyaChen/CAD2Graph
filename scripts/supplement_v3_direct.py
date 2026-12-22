"""Retry and evaluate failed v3 Direct VLM drawings using the fixed repair protocol."""
import os
from pathlib import Path
import runpy

os.environ['CAD2GRAPH_DATASET_VERSION'] = 'v3'
runpy.run_path(str(Path(__file__).with_name('supplement_v2_direct.py')), run_name='__main__')
