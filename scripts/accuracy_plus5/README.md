> 以下命令仅用于已有本地实验归档的环境。仓库不包含这些数据、缓存或归档。

# CAD2KG 第 4–8 轮复核说明

本实验依赖原项目和本地的冻结输入。归档提供实验代码、预测图、评分和审计数据。原图、GT、模型文件、外部调用记录和 pickle 缓存不在包内，未更改正式生产路径。

## 复核现有结果

解压到独立项目副本，核对 output/v3/bench/accuracy_plus5_20261221/manifest.json 所列 SHA-256。用原 scripts/evaluate_benchmark.py 的 evaluate_contour、evaluate_type、evaluate_topology 读取 round_04 至 round_08 下的 pre 和 post 目录，参照 recheck.py 中的 check 调用。评估器依赖 output/v3/gt、data/v3/cad2graph_sagee_gtc.labels.json 与 output/v3/bench/common/manifest.json。以 verified_pre.json、verified_post.json 为原评估器记录。只核对结果表可在解压后的项目副本中直接运行 tables.py。

## 从上游缓存重放

在独立副本中使用空的 accuracy_plus5_20261221 目录。保留上一轮 accuracy70_20261221 的完整冻结目录及本地可信 prepared 缓存、原图、已处理 SVG、原始构件和假设空间、已归一化的 DS-Flash 文本、带折外 SAGE-E 的原 DS-Flash 预测、coverage_20261221 文件、v3 GT、折叠标签表和五折来源记录。上一轮缓存构建见 scripts/accuracy_v3/README.md。输入、前序代码和评估器版本核对见 audit.json 与 manifest.json。仅使用本地生成且可信的 pickle。复现环境为 Windows，按本机目录调整 Python 路径。

```powershell
$env:PYTHONPATH='.experiment_deps;.;scripts;scripts/coverage_v3;scripts/accuracy_v3;output/v3/bench/extended_20261219/assets/post_deps;scripts/accuracy_plus5'
$env:CAD2GRAPH_SKIP_DOTENV='1'
$env:CAD2GRAPH_CONFIG=(Resolve-Path src/config/settings_v3.yaml).Path
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python scripts/accuracy_plus5/experiment.py 4 5 6 7 8
python scripts/accuracy_plus5/recheck.py 4 5 6 7 8
python scripts/accuracy_plus5/verify_plus.py
python scripts/accuracy_plus5/tables.py
```

每轮预测先写入独立目录，全部图纸预测完成后才评分。重放时运行记录会包含当时存在的全部脚本，时间戳及压缩时间可能不同。recheck.py 独立重放空间与类别并根据各轮对应的构图方法输出 JSON-LD。verify_plus.py 在独立子进程中核对固定预测的严格阈值，tables.py 汇总 5 × 140 条记录并检查聚合值。汇总表中的 stop 表示第 8 轮完成预定五轮。逐图表中 precision、recall、f1 均为邻接指标。数值范围为 0–1，报告显示百分数。
