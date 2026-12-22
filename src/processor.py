import os
import json
import copy
import traceback
from pathlib import Path

from matplotlib import pyplot as plt

from src.config.config import settings
from src.io.extractor import ElementExtractor
from src.spatial.factory import create_space_type_classifier
from src.topology.builder import TopologyBuilder
from src.enricher.enricher_pipeline import GraphEnrichmentPipeline
from src.config.labels import get_color
from src.utils.json_to_floorplan_viz import JSONLDVisualizer
from src.utils.svg_ins_viz import visualize_elements


def _classifier_params(classifier_algorithm, llm_topology_context):
    """仅向 LLMMultiStage（及其别名）传入阶段 3 专属参数。"""
    if not llm_topology_context:
        return None
    name = str(classifier_algorithm or 'LLMMultiStage').strip().upper()
    if name not in {'LLMMULTISTAGE', 'LLM', 'MULTISTAGE', 'LLM_MULTI_STAGE'}:
        return None
    return {'topology_context_mode': llm_topology_context}


def process_single_drawing(input_svg_path, output_json_dir, llm_client,
                           contour_algorithm=None, classifier=None, classifier_algorithm=None,
                           llm_topology_context=None, raw_input=None,
                           acd_mode='auto', acd_ablation_output_dir=None, *,
                           whole_floor=False, whole_floor_inputs=None):
    """
    核心原子函数：端到端解析单张 CAD/SVG 图纸（对应评估实验 Exp 1-4）。
    流程：元素提取 → 拓扑白模型构建 → 全链路语义富化 → 可视化。

    Args:
        contour_algorithm: 空间轮廓提取算法注册名，``None`` 时使用配置文件默认值。
        classifier: 已实例化的空间类型识别算法；批量处理时复用同一实例。
        classifier_algorithm: 空间类型识别算法注册名，``classifier`` 为 ``None`` 时使用。

    返回: status_code (str) - "PASSED" 或 "ERROR"
    """
    svg_name = os.path.basename(input_svg_path)
    base_name = os.path.splitext(svg_name)[0]

    # 路径构造
    raw_jsonld_path = os.path.join(str(output_json_dir), f"{base_name}_raw.jsonld")
    enriched_jsonld_path = os.path.join(str(output_json_dir), f"{base_name}.jsonld")
    exp_viz_path = os.path.join(str(settings.viz_dir), f"{base_name}_topology.png")
    skip_preview = os.environ.get('CAD2GRAPH_BENCH_SKIP_PREVIEW') == '1'

    print("\n" + "=" * 60)
    print(f"📐 Processing drawing: {svg_name}")
    print("=" * 60)

    try:
        # ==========================================
        # Phase 1 & 2: Basic parsing & white-model graph construction
        # ==========================================
        print(">>> Phase 1: Recognizing drawing elements...")
        if whole_floor and acd_ablation_output_dir:
            raise ValueError('Paired CSS ablations require the original pipeline')
        if whole_floor_inputs is not None:
            if not whole_floor or raw_input or acd_ablation_output_dir or acd_mode!='auto':
                raise ValueError('Incompatible offline replay options')
            from src.whole_floor.replay import load_upstream
            elements, raw_graph_data, upstream_css, mapping = load_upstream(whole_floor_inputs, input_svg_path)
        else:
            elements = ElementExtractor().process(str(input_svg_path))
        save_dir = str(settings.viz_dir)
        filename = base_name + "_instance.png"
        if not skip_preview:
            visualize_elements(elements, get_color(), save_dir, filename)

        # 提取文本标注及坐标
        raw_room_texts = []
        for elem in elements:
            if elem.get('type') == 'text' or 'text' in elem:
                cord = elem.get('coords', [0, 0])
                raw_room_texts.append({
                    "text": elem.get('text', elem.get('label', '')),
                    "point": (cord[0], cord[1])
                })

        print(">>> Phase 2: Building base topological knowledge graph (geometric white model)...")
        if whole_floor_inputs is not None:
            with open(raw_jsonld_path, 'w', encoding='utf-8') as target:
                json.dump(raw_graph_data, target, ensure_ascii=False, indent=2)
        elif raw_input:
            with open(raw_input, 'r', encoding='utf-8') as source:
                raw_graph_data = json.load(source)
            with open(raw_jsonld_path, 'w', encoding='utf-8') as target:
                json.dump(raw_graph_data, target, ensure_ascii=False, indent=2)
        else:
            topology_builder = TopologyBuilder(
                contour_algorithm=contour_algorithm, llm_client=llm_client,
                llm_model=settings.llm_model,
            )
            topology_builder.build(elements, raw_jsonld_path, source_path=input_svg_path)

        # ==========================================
        # Phase 2.5: Full-chain enrichment pipeline
        # ==========================================
        print(">>> Phase 2.5: Starting full-chain graph enrichment pipeline...")
        with open(raw_jsonld_path, 'r', encoding='utf-8') as f:
            raw_graph_data = json.load(f)

        floor_raw = copy.deepcopy(raw_graph_data) if whole_floor else None
        if classifier is None and whole_floor_inputs is None:
            classifier_params = _classifier_params(
                classifier_algorithm, llm_topology_context
            )
            classifier = create_space_type_classifier(
                classifier_algorithm, params=classifier_params, llm_client=llm_client
            )

        enrichment_pipeline = GraphEnrichmentPipeline(
            raw_graph_data,
            room_texts=raw_room_texts,
            llm_client=llm_client,
            classifier=classifier,
            source_path=input_svg_path,
        )
        if whole_floor_inputs is not None:
            enriched_graph_data = upstream_css
        elif acd_ablation_output_dir:
            if not getattr(classifier, 'supports_composite_split', False):
                raise ValueError('ACD ablation requires a composite-split classifier')
            pre_acd = copy.deepcopy(enrichment_pipeline.run_pre_acd())
            os.makedirs(acd_ablation_output_dir, exist_ok=True)
            pre_name = f'{base_name}_pre_acd.jsonld'
            for destination in (output_json_dir, acd_ablation_output_dir):
                with open(os.path.join(str(destination), pre_name), 'w', encoding='utf-8') as f:
                    json.dump(pre_acd, f, ensure_ascii=False, indent=2)
            off_pipeline = GraphEnrichmentPipeline(
                copy.deepcopy(pre_acd), raw_room_texts, llm_client,
                classifier=classifier, source_path=input_svg_path,
            )
            off_graph = off_pipeline.run_post_acd(acd_mode='off')
            with open(os.path.join(acd_ablation_output_dir, f'{base_name}.jsonld'),
                      'w', encoding='utf-8') as f:
                json.dump(off_graph, f, ensure_ascii=False, indent=2)
            with open(os.path.join(acd_ablation_output_dir, f'{base_name}_raw.jsonld'),
                      'w', encoding='utf-8') as f:
                json.dump(raw_graph_data, f, ensure_ascii=False, indent=2)
            enrichment_pipeline.graph_data = copy.deepcopy(pre_acd)
            enriched_graph_data = enrichment_pipeline.run_post_acd(acd_mode='on')
        else:
            enriched_graph_data = enrichment_pipeline.run_all(acd_mode=acd_mode)

        if whole_floor:
            from src.whole_floor import recover_floor
            if whole_floor_inputs is None:
                mapping = getattr(enrichment_pipeline.classifier, 'last_text_mapping', {}) if raw_room_texts else {}
            enriched_graph_data = recover_floor(input_svg_path, elements, floor_raw,
                                                enriched_graph_data, mapping)

        # 保存富化后的终极图谱
        with open(enriched_jsonld_path, 'w', encoding='utf-8') as f:
            json.dump(enriched_graph_data, f, ensure_ascii=False, indent=2)
        print(f"✅ Enrichment complete! Final graph saved to: {enriched_jsonld_path}")

        if skip_preview:
            print(f'Graph saved: {enriched_jsonld_path}; batch preview rendering skipped.')
            return 'PASSED'

        print(">>> Phase 3: Generating knowledge graph topology visualization...")
        try:
            viz = JSONLDVisualizer(enriched_jsonld_path)
            viz.parse_graph()
            viz.draw(output_path=exp_viz_path)
            plt.close('all')  # 强制释放画布，防止批量处理时引发内存溢出 (OOM)
        except Exception as e:
            print(f"  ⚠️ Graph visualization generation failed: {e}")

        print(f"\n🎉 解析完成：图纸 {svg_name} 已生成富化图谱与可视化。")
        return "PASSED"

    except Exception as e:
        error_details = traceback.format_exc()
        print(f"\n⚠️ 🚨 Drawing {svg_name} encountered a critical error in pipeline, skipping.")
        print("=" * 60)
        print(error_details)
        print("=" * 60 + "\n")
        return "ERROR"


def process_directory(svg_dir, output_json_dir, llm_client,
                      contour_algorithm=None, classifier_algorithm=None,
                      llm_topology_context=None, acd_mode='auto', *,
                      whole_floor=False, whole_floor_inputs=None):
    """
    批量模式：处理指定目录下的所有图纸（仅解析，对应 Exp 1-4）
    """
    svg_files = [f for f in os.listdir(svg_dir) if f.endswith('.svg')]

    if not svg_files:
        print(f"🛑 No SVG files found in directory {svg_dir}, exiting.")
        return

    print(f"🔍 Found {len(svg_files)} drawings to parse, starting automated batch pipeline...\n")

    # 识别算法无逐图状态，整批复用同一实例（同时复用其内部的大模型客户端与归一化器）
    classifier_params = _classifier_params(
        classifier_algorithm, llm_topology_context
    )
    classifier = None if whole_floor_inputs is not None else create_space_type_classifier(
        classifier_algorithm, params=classifier_params, llm_client=llm_client
    )

    total_files = len(svg_files)
    passed_files = 0
    error_files = 0

    for svg_name in svg_files:
        input_svg_path = os.path.join(svg_dir, svg_name)
        status = process_single_drawing(
            input_svg_path, output_json_dir, llm_client,
            contour_algorithm=contour_algorithm,
            classifier=classifier,
            llm_topology_context=llm_topology_context,
            acd_mode=acd_mode,
            whole_floor=whole_floor, whole_floor_inputs=whole_floor_inputs,
        )

        if status == "PASSED":
            passed_files += 1
        else:
            error_files += 1

    # 输出全局汇总统计报告
    print("\n" + "★" * 60)
    print("📊 Batch parsing complete!")
    print(f"Total drawings processed: {total_files}")
    print(f"✅ Parsed successfully: {passed_files}")
    if error_files > 0:
        print(f"⚠️ Errors: {error_files}")
    print("★" * 60)
    return error_files == 0
