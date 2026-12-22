# enricher/enricher_pipeline.py
import copy

from .acd_processor import ACDProcessor
from .geometry_enricher import GeometryEnricher
from .semantic_enricher import SemanticEnricher
from .topology_enricher import TopologyEnricher


class GraphEnrichmentPipeline:
    def __init__(self, raw_graph_dict, room_texts, llm_client=None, classifier=None,
                 source_path=None):
        self.graph_data = raw_graph_dict
        self.room_texts = room_texts
        self.llm_client = llm_client
        # 空间类型识别算法实例；None 表示由 SemanticEnricher 按配置创建
        self.classifier = classifier
        self.source_path = source_path
        # run_all(collect_snapshots=True) 时逐步快照写到这里，供图谱分步浏览器使用
        self.snapshots = []

    def _snapshot(self, stage):
        """记录当前阶段的图谱深拷贝（仅当 collect_snapshots=True 时有值）。"""
        self.snapshots.append({"stage": stage, "graph": copy.deepcopy(self.graph_data)})

    def run_pre_acd(self):
        """Run classification once; the result can be branched for a paired ablation."""
        sem_engine = SemanticEnricher(
            self.graph_data, self.room_texts, self.llm_client, classifier=self.classifier,
            source_path=self.source_path,
        )
        self.graph_data = sem_engine.execute_enrichment()
        self.classifier = sem_engine._classifier
        self._snapshot("semantic")
        self.graph_data = GeometryEnricher(self.graph_data).enrich()
        self._snapshot("geometry")
        return self.graph_data

    def run_post_acd(self, *, acd_mode='auto'):
        """Resume a pre-ACD graph without calling the classifier again."""
        if acd_mode not in ('auto', 'on', 'off'):
            raise ValueError('acd_mode must be auto, on, or off')
        supported = bool(getattr(self.classifier, 'supports_composite_split', False))
        if acd_mode == 'on' and not supported:
            raise ValueError('classifier does not support ACD')
        use_acd = supported if acd_mode == 'auto' else acd_mode == 'on'
        if not use_acd:
            print('[Enricher] 跳过 ACD 复合空间切分')
        self.graph_data = ACDProcessor(self.graph_data, enabled=use_acd).process()
        self._snapshot("acd")
        self.graph_data = GeometryEnricher(self.graph_data).enrich()
        self._snapshot("geometry2")
        self.graph_data = TopologyEnricher(self.graph_data).execute_enrichment()
        self._snapshot("topology")
        return self.graph_data

    def run_all(self, collect_snapshots=False, *, acd_mode='auto'):
        """
        Execute all enrichment steps in strict order.

        Args:
            collect_snapshots: 若为 True，在每一步之后把当前图谱的深拷贝追加到
                ``self.snapshots``（阶段名依次为 semantic/geometry/acd/geometry2/topology），
                用于可视化每个富化阶段给知识图谱带来的变化。
        """
        print("=== Starting full-chain graph enrichment ===")
        self.snapshots = []

        self.run_pre_acd()

        # 3. 近似凸分解（处理复合标签，切分多边形）
        #
        # ⚠️ 这一步是 ``LLMMultiStage`` 方法的**创新能力**，不是通用管线环节：
        # 一个空间被判了多个建筑语义标签时（如 LivingRoom + DiningRoom 共处一个开放区），
        # 用近似凸分解把它切开。没有这个能力的基线（``SAGEE`` 单标签、``TextMatching``）
        # **不应被白送**，否则比的就成了"同一管线换分类器"而不是"方法对方法"。
        # 能力由分类器自己声明（``supports_composite_split``），这里只负责读取。
        #
        # （历史做法：直接 `ACDProcessor(self.graph_data)` 无条件启用 —— 于是只要某个空间
        # 拿到了 ≥2 个 bldg: 标签就会切分，TextMatching 命中多处文字时也会触发。）
        self.run_post_acd(acd_mode=acd_mode)

        print("=== Full-chain enrichment complete ===")
        return self.graph_data
