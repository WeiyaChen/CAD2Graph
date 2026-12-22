"""Skip redundant backbone files during inference from a full GraphGym checkpoint.

Use only in an isolated VecFloorSeg source copy. GraphGym's load_ckpt then loads
the complete model_state with strict=True; a missing/incompatible checkpoint
still fails the benchmark. This avoids downloading four training initializers.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--vf-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.vf_root.resolve()
    encoder = root / 'graphgym/custom_graphgym/encoder/node_edge_encoder.py'
    network = root / 'graphgym/custom_graphgym/network/cubicasa_img_gnn.py'
    marker = "CAD2GRAPH_SKIP_VFS_PRETRAINED"

    old_vgg = """        state_dict = torch.load('./models/vgg16_bn-torch.pth')
        self.load_state_dict(state_dict)
"""
    new_vgg = """        if os.environ.get('CAD2GRAPH_SKIP_VFS_PRETRAINED') != '1':
            state_dict = torch.load('./models/vgg16_bn-torch.pth')
            self.load_state_dict(state_dict)
"""
    old_resnet = """        if issubclass(block, BasicBlock):
            state_dict = torch.load('./models/resnet34-torch.pth')
            # pass
        elif issubclass(block, Bottleneck):
            # state_dict = torch.load('./models/resnet50_v1c-2cccc1ad.pth')
            if layers[2] == 6:
                state_dict = torch.load('./models/resnet50-torch.pth')
            else:
                state_dict = torch.load('./models/resnet101-torch.pth')
            # pass
        else:
            raise NotImplementedError('wrong reset block and layer settings, check!')
        self.load_state_dict(state_dict)
"""
    new_resnet = """        if os.environ.get('CAD2GRAPH_SKIP_VFS_PRETRAINED') != '1':
            if issubclass(block, BasicBlock):
                state_dict = torch.load('./models/resnet34-torch.pth')
            elif issubclass(block, Bottleneck):
                if layers[2] == 6:
                    state_dict = torch.load('./models/resnet50-torch.pth')
                else:
                    state_dict = torch.load('./models/resnet101-torch.pth')
            else:
                raise NotImplementedError('wrong reset block and layer settings, check!')
            self.load_state_dict(state_dict)
"""
    old_network = """        if isinstance(self.imgEncoder, ResNetEncoder):
            state_dict = torch.load('./models/resnet34-torch.pth')
            self.imgEncoder.load_state_dict(state_dict)
"""
    new_network = """        if (isinstance(self.imgEncoder, ResNetEncoder)
                and os.environ.get('CAD2GRAPH_SKIP_VFS_PRETRAINED') != '1'):
            state_dict = torch.load('./models/resnet34-torch.pth')
            self.imgEncoder.load_state_dict(state_dict)
"""
    texts = {encoder: encoder.read_text(encoding='utf-8'),
             network: network.read_text(encoding='utf-8')}
    if marker in texts[encoder] and marker in texts[network]:
        print('already patched')
        return 0
    for path, old in ((encoder, old_vgg), (encoder, old_resnet), (network, old_network)):
        if texts[path].count(old) != 1:
            raise RuntimeError(f'expected source block not found exactly once in {path}')
    texts[encoder] = texts[encoder].replace('import torch\n', 'import os\nimport torch\n', 1)
    texts[encoder] = texts[encoder].replace(old_vgg, new_vgg).replace(old_resnet, new_resnet)
    texts[network] = texts[network].replace('import torch\n', 'import os\nimport torch\n', 1)
    texts[network] = texts[network].replace(old_network, new_network)
    for path, updated in texts.items():
        backup = path.with_suffix(path.suffix + '.pretrain_orig')
        backup.write_bytes(path.read_bytes())
        path.write_text(updated, encoding='utf-8')
    print('patched isolated VecFloorSeg import-time pretrain loading')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
