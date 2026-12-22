"""Apply the existing v1 targeted PyG overlay inside the isolated VFS environment."""
import argparse
import json
from pathlib import Path
import shutil
import site
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--vf-root', required=True, type=Path)
    args = ap.parse_args()
    project = Path(__file__).resolve().parents[1]
    packages = Path(site.getsitepackages()[0])
    source = args.vf_root / 'torch_geometric/graphgym'
    target = packages / 'torch_geometric/graphgym'
    for path in source.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts and path.suffix == '.py':
            destination = target / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
    deepgcn = packages / 'torch_geometric/nn/models/deepgcn.py'
    shutil.copy2(args.vf_root / 'torch_geometric/nn/models/deepgcn.py', deepgcn)
    init = deepgcn.parent / '__init__.py'
    text = init.read_text(encoding='utf-8')
    if 'from .deepgcn import MyDeepGCNLayer' not in text:
        init.write_text(text + '\nfrom .deepgcn import MyDeepGCNLayer\n__all__.append("MyDeepGCNLayer")\n', encoding='utf-8')
    subprocess.run([sys.executable, str(project / 'scripts/patch_vecfloorseg_pyg23_compat.py'),
                    '--env-python', sys.executable], check=True)
    import torch
    import torch_geometric
    import torch_scatter
    from torch_geometric.nn.models import MyDeepGCNLayer
    print(json.dumps({'python': sys.executable, 'torch': torch.__version__,
                      'torch_geometric': torch_geometric.__version__,
                      'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
                      'vf_root': str(args.vf_root), 'project_root': str(project)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
