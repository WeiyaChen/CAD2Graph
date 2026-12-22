"""Resolve dataset locations while keeping historical source manifests intact."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
DATA_ROOT = WORKSPACE_ROOT / '03_数据'


def resolve_source(value):
    """Map old workspace-relative source references to their organized location."""
    value = str(value).replace('\\', '/')
    path = Path(value)
    if path.is_absolute():
        try:
            path = path.relative_to(WORKSPACE_ROOT)
        except ValueError:
            return path
    if not path.parts:
        return WORKSPACE_ROOT
    first = path.parts[0]
    if first in ('cad_dataset', 'cad_dataset_v2', 'cad_dataset_v3'):
        return DATA_ROOT / path
    if first in ('CADSpace-140-dxf', '数据集 - 修改-140个'):
        return DATA_ROOT / 'sources' / path
    return WORKSPACE_ROOT / path
