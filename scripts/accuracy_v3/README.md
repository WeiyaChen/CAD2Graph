> 以下命令仅用于已有本地实验归档的环境。仓库不包含这些数据、缓存或归档。

# 端到端开发实验复现

在 CAD2Graph 项目根目录使用 Python 3.13、Shapely 2.1.2、GEOS 3.13.1、OpenCV 4.12.0 和原项目依赖。实际环境版本见结果目录 audit.json。

## 数据依赖

- 原始 input_data/v3/svg、已冻结的图元识别结果及 scripts/coverage_v3/prepare.py 生成的本地可信输入缓存。
- output/v3/bench/anchored_evidence_20261214 里的 DS-Flash 归一化与 CDT 输出，以及前次 coverage_20261221 轮次文件。只使用已保存预测。第 3 轮预测只读取原生图层、原生文字及已有归一化、构件、旧预测和上一阶段切分前候选。
- 本地评分需要 output/v3/gt、冻结的 v3 类别表和按图五折来源记录。程序加载本项目生成的 pickle 缓存，避免使用来自未知来源的文件。

## 入口

在独立副本中使用空的 output/v3/bench/accuracy70_20261221 目录，避免覆盖归档。下列命令对应本次三个已冻结方案。它们不需要联网或重训。环境变量配置为本项目 Windows 路径。

```powershell
$env:PYTHONPATH='.experiment_deps;.;scripts;scripts/coverage_v3;scripts/accuracy_v3;output/v3/bench/extended_20261219/assets/post_deps'
$env:CAD2GRAPH_SKIP_DOTENV='1'
$env:CAD2GRAPH_CONFIG=(Resolve-Path src/config/settings_v3.yaml).Path
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python scripts/accuracy_v3/inputs.py
python scripts/accuracy_v3/runner.py 1 2 3
python scripts/accuracy_v3/validate.py
python scripts/accuracy_v3/audit.py
python scripts/accuracy_v3/package.py
python scripts/accuracy_v3/archive.py
```

runner.py 按轮次停止。每轮的几何与功能预测封存后才评分。模型重放依赖此前真实运行的上游结果。validate.py 从冻结输出重建空间图，使用原项目 BotGraphGenerator 对预测门与区域建立连接并按相交关系补边，在 v3 评估器下核对每张图和总体。audit.py 单独在子进程里切换匹配口径以验证敏感性，保持原始评估器不变。

## 结果

summary.csv 和 per_drawing.csv 保存 0–1 比例，report.md 显示百分数。round_03/pre 为当前文字分区前的轮廓，round_03/post 为带类别和邻接的结果。verified_pre.json 和 verified_post.json 为原评估器的输出。独立复核只需解压对应结果目录，按原项目接口载入 pre 和 post 即可，不需要重建模型预测。内部归档不含原始 CAD、GT 文件、模型请求、密钥或 pickle 缓存。
