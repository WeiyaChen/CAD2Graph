"""Output bridge: VecFloorSeg per-region predictions -> room polygons in mm.

Runs in the **cadruler** env (needs only numpy + shapely).

Why the triangle table is needed: the author's merged pkl keeps ``merge2tri``
(region -> triangle ids) but *not* the triangle->vertex table, so a region's
geometry cannot be rebuilt from the prediction alone.  ``build_dataset.py``
therefore dumps ``triangles.npz`` alongside, and this module dissolves the
triangles of each predicted label into polygons.

设计红线（改这个文件前先读）
----------------------------
本模块**只负责把模型已经做出的判断如实呈现**，不得借后处理去"提升/修正"模型效果：

* **最小判断单位是区域**（对偶图节点，即 ``merge2tri`` 的键）。实例口径照抄作者
  ``Metrics/room_integrity.py::primitiveBipartite`` —— "同类标签的连通分量"；
  它先把 ``Wall(2)`` / ``Railing(8)`` 涂成 background，再对 ``range(1, 12)``
  逐个取连通分量，所以 ``Outdoor(1)`` **是**实例。见 ``DEFAULT_INSTANCE_LABELS``。
* 因此"同标签三角形合并"不是可选的优化，而是作者定义本身；反过来，**不要在
  这里新增跨越区域边界的拆分/合并规则**（那等于替模型改结论）。
* 默认**不做任何几何过滤**（面积/净宽/紧凑度/简化）。``SpaceShapeFilter`` 是给
  CDT/RGP 用的启发式，会把模型认对的小房间、窄走廊当"墙缝/墙腔"删掉；
  要用必须显式开启（``min_area_mm2`` / ``shape_filter`` 参数）。
* 只做**表达上必要**的有效性处理：顶点不足 3 个、面积非正、自交（``buffer(0)``）。
  这些属于"表达不出来"，不是"结论"。
* 已知未表达能力：``SpatialContour.geometry`` 只有外环，**洞（例如屋内的柱子、
  天井）会被填实**；这是数据模型的限制，不是这里的取舍。
"""
from __future__ import annotations

import os
from typing import Any, Iterable, Sequence

import numpy as np

# ``ISpatialContourExtractor`` contract: closed exterior rings, millimetres.
# Class ids used by the author's CUBI label space:
#   0 background, 1 Outdoor, 2 Wall, 3 Kitchen, 4 Dining, 5 Bedroom, 6 Bath,
#   7 Entrance, 8 Railing, 9 Closet, 10 Garage, 11 Corridor
#
#: 作者的**实例类**：除 background(0) / Wall(2) / Railing(8) 之外的全部类别。
#: 依据 ``Metrics/room_integrity.py::primitiveBipartite`` —— 它只把 Wall/Railing
#: 涂成 background，然后 ``for i in range(1, len(CLASSES))`` 逐个取连通分量，
#: 所以 ``Outdoor(1)`` 是一个实例。
#:
#: ``Outdoor(1)`` 究竟是什么（CubiCasa5k ``floortrans/loaders/house.py``）::
#:
#:     all_rooms    = {"Background": 0,  # Not in data. The default outside label
#:                     ..., "Outdoor": 40, ...}
#:     rooms_selected = {"Outdoor": 1, ..., "Background": 0, "Wall": 2, "Railing": 8}
#:
#: 即 **"图外/未标注的空白"是 ``Background(0)``，不是 ``Outdoor(1)``**；``Outdoor``
#: 是 SVG 里 ``class="Space Outdoor"`` 那种真实房间标注 = 属于本户的室外空间
#: （阳台 / 露台 / 庭院这一类）。CubiCasa 的 65 项房间词表里**没有 ``Balcony``**，
#: 阳台就落在这个类里；作者移植 R2V 时这一类更是直接叫 ``balcony``
#: （``Metrics/room_integrity.py::R2V_CLASSES``）。
#:
#: 所以：**把 1 算作空间 = 阳台算空间；把 1 漏掉才是 bug**（静默丢掉模型认出来的空间）。
DEFAULT_INSTANCE_LABELS = frozenset({1, 3, 4, 5, 6, 7, 9, 10, 11})
#: 旧名字（``contours/vecfloorseg.py`` 还在引用）；语义已按上面的口径修正。
DEFAULT_ROOM_LABELS = DEFAULT_INSTANCE_LABELS
CANDIDATE_ROOM_LABELS = DEFAULT_INSTANCE_LABELS
# The explicit historical control excluded Outdoor.
CURRENT_ROOM_LABELS = DEFAULT_INSTANCE_LABELS - {1}
#: 不构成空间的类别：背景 / 墙 / 栏杆。
EXCLUDED_LABELS = frozenset({0, 2, 8})


class TriangleTable:
    """The triangulation the bridge kept, in **scaled** author coordinates."""

    def __init__(self, npz_path: str):
        data = np.load(npz_path, allow_pickle=False)
        self.vertices = np.asarray(data['vertices'], dtype=np.float64)   # (N,2) *50
        self.triangles = np.asarray(data['triangles'], dtype=np.int64)   # (T,3)
        self.scale_coeff = float(np.asarray(data['scale_coeff']).reshape(-1)[0])
        self.canvas = np.asarray(data['canvas']).reshape(-1)             # (w,h)
        ids = np.asarray(data['merge2tri_ids'], dtype=np.int64)
        flat = np.asarray(data['merge2tri_flat'], dtype=np.int64)
        sizes = np.asarray(data['merge2tri_sizes'], dtype=np.int64)
        # 可视化用：``extendCornerWall`` 新增的封缝线段（旧 npz 里没有这个键）。
        if 'ext_segments' in data:
            self.extension_segments = np.asarray(
                data['ext_segments'], dtype=np.int64).reshape(-1, 2)
        else:
            self.extension_segments = np.zeros((0, 2), dtype=np.int64)
        self.merge2tri: dict[int, list[int]] = {}
        pos = 0
        for rid, size in zip(ids.tolist(), sizes.tolist()):
            self.merge2tri[int(rid)] = flat[pos:pos + size].tolist()
            pos += size

    def triangle_points_px(self) -> np.ndarray:
        """(T,3,2) triangle corners in **pixel** space (scaled coords undone)."""
        return self.vertices[self.triangles] / self.scale_coeff

    def label_per_triangle(self, region_pred: Sequence[int]) -> np.ndarray:
        """Expand per-region predictions to per-triangle labels."""
        out = np.full((len(self.triangles),), -1, dtype=np.int64)
        for region_id, tri_ids in self.merge2tri.items():
            if region_id >= len(region_pred):
                continue
            out[np.asarray(tri_ids, dtype=np.int64)] = int(region_pred[region_id])
        return out


def _polygonize(rings: Iterable[np.ndarray]) -> Any:
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    polys = []
    for ring in rings:
        if len(ring) < 3:
            continue
        try:
            poly = Polygon(ring)
        except Exception:
            continue
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.area <= 0:
            continue
        polys.append(poly)
    if not polys:
        return None
    return unary_union(polys)


def regions_to_contours(table: TriangleTable, region_pred: Sequence[int],
                        transform: dict[str, Any],
                        keep_labels: Iterable[int] | None = None,
                        min_area_mm2: float = 0.0,
                        simplify_tol_mm: float = 0.0,
                        shape_filter: Any = None) -> tuple[list[Any], list[Any]]:
    """Dissolve same-label triangles into room polygons.

    **默认不做任何过滤**（``min_area_mm2=0`` / ``shape_filter=None`` /
    ``simplify_tol_mm=0``）：模型说哪些区域是空间，就原样输出哪些多边形。
    传入非零阈值 / 形状过滤器才会丢东西，那是调用方有意为之的取舍。

    "同标签"就合并是**作者自己的实例定义**（``room_integrity.py`` 里 pred 的实例 =
    同类标签的连通分量），不是这里的启发式：作者数据里两条同类房间之间有"墙带区域"
    （被判成 ``Wall(2)`` → 背景），自然就是两个实例；我们的墙是 0 厚中线、不存在
    墙带区域，所以两条相邻同类房间会合成一个 —— 这是我们**输入表示**的后果，不应
    在后处理里偷偷拆开。

    Returns ``(contours, debug_triangles_px)`` where ``contours`` is a list of
    ``SpatialContour`` and ``debug_triangles_px`` the (T,3,2) array used.
    """
    from src.spatial.domain import SpatialContour
    from shapely.geometry import Polygon

    keep = set(DEFAULT_INSTANCE_LABELS if keep_labels is None else keep_labels)
    tri_pts_px = table.triangle_points_px()
    tri_labels = table.label_per_triangle(region_pred)

    mm_per_px = 1.0 / float(transform['scale'])
    to_mm = _make_to_mm(transform)

    contours: list[Any] = []
    counter = 0
    for label in sorted(keep):
        sel = np.where(tri_labels == label)[0]
        if sel.size == 0:
            continue
        ring_px = _polygonize(tri_pts_px[sel])
        if ring_px is None:
            continue
        parts = list(getattr(ring_px, 'geoms', [ring_px]))
        for part in parts:
            if simplify_tol_mm > 0:
                part = part.simplify(simplify_tol_mm * mm_per_px, preserve_topology=True)
            poly_mm = _to_mm_polygon(part, to_mm)
            if poly_mm is None or poly_mm.area < min_area_mm2:
                continue
            if shape_filter is not None:
                try:
                    if shape_filter.check(poly_mm) is not None:
                        continue
                except Exception:
                    pass
            counter += 1
            contours.append(SpatialContour(
                id='Space_%03d' % counter,
                label='Unknown',
                geometry=[(float(x), float(y)) for x, y in poly_mm.exterior.coords],
            ))
    return contours, tri_pts_px


def _make_to_mm(transform: dict[str, Any]):
    scale = float(transform['scale'])
    off_x = float(transform['off_x'])
    off_y = float(transform['off_y'])
    bbox = transform['bbox']
    height = float(transform['height'])
    y0 = float(bbox[1])

    def to_mm(px: float, py: float) -> tuple[float, float]:
        x = (px - off_x) / scale
        y = y0 + (height - off_y - py) / scale
        return x, y

    return to_mm


def _to_mm_polygon(poly_px: Any, to_mm) -> Any:
    from shapely.geometry import Polygon
    try:
        coords = [to_mm(x, y) for x, y in poly_px.exterior.coords]
        out = Polygon(coords)
        return out.buffer(0) if not out.is_valid else out
    except Exception:
        return None


def load_predictions(result_pkl: str) -> tuple[list[int], str]:
    """Read ``pred`` (per merged region) from ``{val,test}_result.pkl``.

    Entry layout (``model.has_aux=True``):
        (filename, pred, gt, aux_pred, aux_gt, valid_edge)
    """
    import pickle

    with open(result_pkl, 'rb') as f:
        data = pickle.load(f)
    if not data:
        raise ValueError('empty prediction file: %s' % result_pkl)
    entry = data[0]
    filename = entry[0]
    if isinstance(filename, (list, tuple)):
        filename = filename[0] if filename else ''
    pred = np.asarray(entry[1]).reshape(-1).astype(int).tolist()
    return pred, str(filename)


def find_result_pkl(run_dir: str, prefer: str = 'val') -> str:
    """Locate ``{val,test}_result.pkl`` under a GraphGym run dir."""
    order = [prefer] + [s for s in ('val', 'test') if s != prefer]
    for split in order:
        p = os.path.join(run_dir, '%s_result.pkl' % split)
        if os.path.exists(p):
            return p
    raise FileNotFoundError('no *_result.pkl under %s' % run_dir)
