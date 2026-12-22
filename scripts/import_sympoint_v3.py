"""Import verified SymPointV2 predictions into the isolated v3 input tree."""
import os
from pathlib import Path
import runpy

os.environ['CAD2GRAPH_DATASET_VERSION'] = 'v3'
runpy.run_path(str(Path(__file__).with_name('import_sympoint_v2.py')), run_name='__main__')
