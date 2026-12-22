# CAD2KG 整层恢复

## 仓库示例

在已安装依赖的仓库根目录运行以下命令。示例使用已有的 SVG 和构件预测，不需要 API 密钥或 GPU。

    python -m src.main --mode SINGLE --target-file sample.svg --classifier-algo TextMatching --whole-floor --output-dir output/example
    python -m src.utils.kg_browser --input output/example/sample.jsonld --final-only --out-dir output/preview

## 常规使用（以下 v3 示例需要额外数据）

从 CAD2Graph 根目录运行，按原方式提供原生 SVG、匹配的检测结果和分类器配置。网页仍接收 DXF 并执行原转换步骤。在单图分析页勾选 **Recover the whole floor and link components** 或在主程序增加 `--whole-floor`。已配置的语言模型可能在上游分类时调用。整层模块本身不请求模型、不读取 GT 或历史实验目录。

    python -m src.main --config src/config/settings_v3.yaml --mode SINGLE --target-file "2suite (1).svg" --whole-floor --output-dir output/my_floor
    python -m src.main --config src/config/settings_v3.yaml --mode BATCH --target-dir . --whole-floor --output-dir output/my_batch
    python -m src.utils.kg_browser --input "output/my_floor/2suite (1).jsonld" --final-only --out-dir output/my_preview

沿用项目既有运行环境和 CAD2GRAPH_CONFIG 设置。程序运行时导入的模块使用全局配置，选择 v3 时请在启动进程前将 CAD2GRAPH_CONFIG 也设为 src/config/settings_v3.yaml。若要离线检查普通图纸，可明确选择 `--classifier-algo TextMatching`。整层有序 Voronoi 分区需要 Shapely 2.1 及 GEOS 3.12 或更新版本。

## 接口与含义

- 省略新开关时保留原流程及 CSS 消融入口。Python 调用 `process_single_drawing` 和 `process_directory` 使用可选的关键字参数 `whole_floor=True`。命令行的 SINGLE 和 BATCH 保留原返回约定。
- 输入的原始文件、预测构件和配置沿用原命名。输出仍为同一目录下的 `<图名>_raw.jsonld` 和 `<图名>.jsonld`，同名重跑会覆盖文件。前者是初始图，后者是最终知识图谱。空间几何采用带 `@type=geo:wktLiteral` 和 `@value` 的原 WKT 容器，坐标单位为毫米。
- 整层模式可以补回、拆分或合并空间。保留论文空间编号及其引用，每张图单独解释 ID。请从当前文件的关系查找端点，不要用旧空间序号推断对应关系。
- `props:clearWidth` 对走廊沿用原非相邻边最小距离（米，保留两位小数），短折线可能导致零值。门沿用开口估计，对新增门扇弧线采用半径估计。`props:typicalWidth` 仅为整层走廊的典型宽度（米）。在最小旋转矩形坐标系中取 17 × 17 网格内部采样点，取穿过每点的两条正交弦中较短者，再取中位数。两者都不能直接证明满足规范要求。
- 无厚度的检测框采用 LineString，浏览器平面图和导出的套型 PNG 按线段绘制。门连接与空间邻接语义不同，门无明确双侧时允许空连接。

## 离线回放（需要自行准备研究缓存）

同样的命令行和文件格式不能保证更换上游模型后仍有相同预测。重现本文结果时沿用论文既有检测、CSS 后图与 DS-Flash 映射，实际执行整层轮廓恢复、功能赋类、连边、构件关联与属性计算。离线重放只读取对应的处理后 SVG、原图和上游记录，校验原图及处理后 SVG 的哈希。无需联网或新模型推理。

    python -m src.main --config src/config/settings_v3.yaml --mode SINGLE --target-file "2suite (1).svg" --whole-floor --whole-floor-inputs output/v3/whole_floor_runtime/verified/inputs --output-dir output/my_replay

下列回归命令使用本地原始研究缓存，两个目的目录均应为新目录。第一步通过主程序执行全部 140 张。第二步对照原始图谱，检验两种宽度和线段渲染，并导出仅含最终图的目录。最后两步重评分和 RDF 回读分别需要论文评价环境与 RDFLib。

    python scripts/whole_floor_kg/runtime_regression.py output/test_run
    python scripts/whole_floor_kg/runtime_check.py output/test_run output/test_result
    python scripts/whole_floor_kg/rescore_kg.py --output output/test_result
    python scripts/whole_floor_kg/rdf_check.py --output output/test_result
