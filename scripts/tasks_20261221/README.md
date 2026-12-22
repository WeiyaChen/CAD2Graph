> 以下命令仅用于已有本地实验归档的环境。仓库不包含这些数据、缓存或归档。

# 分任务重评复核

本地实验目录为 CAD2Graph/output/v3/bench/tasks_20261221。report.md 是简表，comparisons.md 包含 62 组结果。summary.csv 和 per_drawing.csv 使用 0–1 比例。scores 下以编号区分各组，保存逐图评分、聚合、实际图路径、阈值、比较符及输入文件哈希。汇总 Accuracy 与 Macro-F1 从合并混淆矩阵计算，逐图 F1 不参与直接平均。没有满足阈值的配对时，汇总表和报告中的 matched mIoU 留空，底层评估器以 0 占位。

## 复核入口

在 CAD2Graph 项目副本运行。完整重放需要原项目的本地依赖、v3 数据、原始基线和第 8 轮结果、可信的前序 prepared 缓存。先保留只读原始证据，再在空的 tasks_20261221 输出目录执行下列命令。若已有归档，只需用 check.py 和 report.py 校验当前结果。check.py 需访问上游文件并按哈希核对，用新生成的缓存替代时需核查原始来源。内部归档不含原图、GT、模型或缓存。

```powershell
$env:PYTHONPATH='.experiment_deps;.;scripts;output/v3/bench/extended_20261219/assets/post_deps;scripts/coverage_v3;scripts/accuracy_v3;scripts/accuracy_plus5'
$env:CAD2GRAPH_CONFIG=(Resolve-Path src/config/settings_v3.yaml).Path
$env:CAD2GRAPH_SKIP_DOTENV='1'
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python scripts/tasks_20261221/fixed.py
python scripts/tasks_20261221/rescore.py
python scripts/tasks_20261221/check.py
python scripts/tasks_20261221/report.py
```

fixed.py 只给分类器传入预测侧字段和各自固定输入下的原 DS-Flash 预测。固定 GT 只作诊断。构图对照在第 8 轮输出上锁定节点 ID、轮廓和类别。controls.json 中的旧 v3 分数仅供回放自检，不能用于新表。rescore.py 仅在当前评估进程中替换匹配函数，严格比较大于号，无质心回退。保留项目标签折叠、投票和边聚合规则。check.py 复核每组图纸、逐图值、合并混淆矩阵与边计数，独立计算第 8 轮稠密 IoU 矩阵和图边集合。

代码、数据来源及结果摘要均可按 manifest.json 复核。归档中的全部实验代码均在独立目录，未改动论文主表生成器或原评估器。
