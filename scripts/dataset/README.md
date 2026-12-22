# 数据处理工具

从 CAD2Graph 根目录使用 Python 运行脚本，例如：

```powershell
python scripts/dataset/v2/verify_delivery.py
```

- `v2/`：原 cad_dataset_v2/scripts 中的整理、审计、配对和报告工具。
- `v3/`：原 cad_dataset_v3/scripts 中的构建脚本。
- `layout.py`：数据目录定位与历史来源引用解析。
- DWG 转换程序：`tools/dataset/libredwg-0.14-win64/dwg2dxf.exe`。

数据本体位于工作区 `03_数据/`。目录整理没有执行构建、清理或重新标注脚本；运行前仍应阅读脚本说明及相应数据验收报告，部分历史脚本会重建派生文件。

运行 v2/prepare_dataset.py 前，在数据目录 ../03_数据/cad_dataset_v2/ 下创建本地 source_ids.json。用 JSON 对象将每个新增来源文件夹名映射到唯一且稳定的匿名编号，例如 {"folder_A": "group01"}。保留已有数据所用的编号以便匹配历史清单。该文件和生成的清单留在本地。
