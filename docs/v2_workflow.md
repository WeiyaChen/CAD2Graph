# Versioned input data and optional models

The default profile uses the examples in this repository. The v2 and v3 profiles require separate drawings, annotations and matching per-drawing predictions. Only the category maps for these profiles are included. A v1 checkpoint uses a different label space.

## 配置和版本隔离

从 CAD2Graph 根目录运行，先选择配置，使主进程和所有子模块读取同一个版本：

```powershell
$env:CAD2GRAPH_CONFIG = 'src/config/settings_v2.yaml'
```

不要只给 `src.main` 传 `--config` 来代替这个环境变量：部分模块在导入时就实例化配置。

| 内容 | v2 路径 |
|---|---|
| raw / annotated DXF | `../03_数据/cad_dataset_v2/raw` / `../03_数据/cad_dataset_v2/annotated` |
| SVG | `input_data/v2/svg` |
| 经验证的实例预测 | `input_data/v2/pickle` |
| GT、可视化、中间图和系统图谱 | `output/v2/` 下对应子目录 |
| SAGE-E 数据和权重（后续生成） | `data/v2/` |
| 正式 benchmark（后续生成） | `output/v2/bench` |

原 `settings.yaml` 为 v1，不受 v2 覆盖。新增配置的 `spatial` 算法参数与 v1 相同，回归检查覆盖这一约束。

v2 GT 识别公共走道别名、储藏室和水电机房。水井/电井相关旧类别统一映射 EquipmentRoom；原始标注文件不改写。室内/室外区别仍需要人工标注复核，代码不根据文字自动验证空间是否室内。

原始标注保留 SunRoom；为了保持当前 v1 的 CORE 评分规则，SunRoom 在评估层仍折叠为 Balcony，主/次/公共走廊仍折叠为 Corridor。v1 的 VentilationRoom → ElectricalRoom 随水电类别合并转为 EquipmentRoom。标注定义与评分折叠分别记录，v2 与 v3 的 CORE 类别表见各自的 cad2graph_sagee_gtc.labels.json。

## Working with v3

Replace v2 with v3 in the profile name and paths above. Set CAD2GRAPH_CONFIG before starting Python. The workflow scripts also expect the original pairing manifests. For a single SVG with a trusted prediction of the same basename, use the [whole-floor commands](whole_floor.md) directly.

The batch launchers use the active Python interpreter. Set CAD2GRAPH_TRAIN_PYTHON to the training interpreter if PyTorch is in a separate environment. The full Windows sequence also requires a configured Ubuntu WSL environment for VecFloorSeg. Review the scripts before running an online stage as it can send drawing content to the configured provider and incur fees.

## SymPointV2

Existing example predictions work without this dependency. To run new inference in a separate CUDA environment, start from the [SymPointV2 repository](https://github.com/nicehuster/SymPointV2) and apply the integration changes from the CAD2Graph root.

    git clone https://github.com/nicehuster/SymPointV2.git third_party/SymPointV2
    git -C third_party/SymPointV2 checkout 69c6f92b2fb955c0851a1a88f8f6e8ea26a937e5
    git -C third_party/SymPointV2 apply ../../scripts/sympoint/cad2graph.patch
    python scripts/download_public_weights.py --public-only
    python scripts/download_public_weights.py --public-only --check-only

The patch adapts SVG preprocessing, point interpolation and per-drawing prediction export. It also supplies the inference configuration. The downloader fetches about 1 GB including the four VecFloorSeg backbones. It verifies sizes and SHA-256 digests from [the manifest](../models/public_weights.json). The separate project-trained VecFloorSeg checkpoint must be supplied independently for that baseline. Omit --public-only to check it too.

Use the [environment notes](../scripts/sympoint_v2_requirements.txt) and the upstream pointops build instructions. Check paths in that environment before running inference.

    python scripts/infer_sympoint_v3.py --sympoint-root third_party/SymPointV2 --svg-dir input_data/v3/svg --work-dir output/sympoint_run --all --dry-run

Remove --dry-run only after reviewing the dependency and input checks. Use a fresh working directory. Predictions must preserve SVG primitive order.

## Benchmark scope

The [original benchmark](benchmark_protocol.md) covers the v1 dataset. The versioned research scripts under scripts/ use separate experimental inputs. In particular, the numbered ablations, strict rescoring and replay checks require frozen intermediate graphs, run manifests and fold weights that are outside this repository. They are independent of the normal CLI and web application.
