"""VecFloorSeg input bridge — CAD2Graph geometry -> the author's dataset format.

Runs in the **vecfloorseg** conda env (needs numpy / triangle / matplotlib and the
author's own modules from ``third_party/VecFloorSeg``).  It is invoked as a
subprocess by ``runner.py`` and must never be imported from the cadruler env.

Why this exists
---------------
The author's preprocessing chain is ``model.svg -> SVGParserCUBI ->
delaunayTriangulation -> graph building -> pkl``.  The SVG only serves to build a
**PSLG** (``{vertex: [id, neighbours...]}``), and CAD2Graph already *has* that
geometry, so we skip SVG parsing entirely and reuse every algorithmic step:

    isLineIntersection -> extendCornerWall -> tr.triangulate
    -> _genTriangleGraph -> buildDualRelationship -> graphCrune

Two deliberate deviations, both verified safe:

1. **No annotation raster voting.**  ``triangleCorrespondingLabel`` would need
   skimage + a palette PNG.  ``graphCrune``'s region merging is 100 % topological
   (labels are only read *after* grouping, to compute the per-region label and the
   PARTITION flag), so for inference we synthesise ``triangles_label = 255``
   (IGNORE) and compute ``triangles_area`` with the shoelace formula.  Every
   geometry-bearing output is bit-identical to a run with perfect labels.
2. **We keep the triangle table.**  The merged pkl has no ``triangles`` key, so
   room polygons cannot be recovered from the prediction alone — we dump
   ``triangles.npz`` for the output bridge.

Input:  a JSON spec (pixel coordinates, see ``runner.py`` / ``geometry.py``)
Output: <dataset_dir>/merge_<split>_phase_V10.pkl
        <dataset_dir>/<split>.txt
        <dataset_dir>/img_dir/<split>/<sample_id>.png
        <work_dir>/triangles.npz
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import pickle
import sys

import numpy as np

# --------------------------------------------------------------------------- #
# the author's modules live at <VecFloorSeg>/ ; make them importable
# --------------------------------------------------------------------------- #
VFS_ROOT = os.environ.get('VECFLOORSEG_ROOT') or os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..', 'third_party', 'VecFloorSeg')
)
if VFS_ROOT not in sys.path:
    sys.path.insert(0, VFS_ROOT)

from DataPreparation.SvgProcessing_CubiCasa import (  # noqa: E402
    _genTriangleGraph,
    buildDualRelationship,
)
from Utils.extendWall import extendCornerWall  # noqa: E402
from Utils.graphicsUtilsRe import graphCrune, isLineIntersection  # noqa: E402

import triangle as tr  # noqa: E402

# the door/window slots are SWAPPED by the author's parser (see the design doc §3.1):
#   primitiveDoors  <- <g id="Window">   (drawn black, typed DOORTYPE  = 2)
#   primitiveWindows<- <g id="Door">     (drawn blue,  typed WINDOWTYPE = 3)
# We therefore feed windows into the ``doors`` slot below to stay consistent with
# the trained model's feature semantics.
SCALE_COEFF = 50          # author's `s`: coords are multiplied by this internally
IMG_SIZE = 512            # released images are 512x512 RGBA

# Synthetic label for every triangle.  The author's ``IGNORE_LABEL = 255`` is
# NOT usable here: ``graphgym/contrib/loss/data_imbalance_loss.py`` builds a
# one-hot via ``scatter_`` over ``dim_out`` (= 12) classes, so a 255 target trips
# a CUDA device-side assert ("index out of bounds" in ScatterGatherKernel).
# Region merging, the merged centroids and every edge mapping are provably
# independent of the labels (see docs/vecfloorseg_adapter_design.md §2.3), so any
# valid class id is fine and the main head is unaffected.
SYNTHETIC_LABEL = 0

#: 延长不得超过自身边长的这么多倍（= 作者的 ``EXTEND_UPPER_BOUND``，vendored 源码里被
#: 注释掉了，这里用 ``calInsecPt`` 返回的 ``coeffLambda`` 把它恢复回来）。
#:
#: ``Utils/extendWall.py`` 对每个二度顶点，把它较长那条边的**无限延长线**与最近的
#: 其它线段求交，再从顶点连一条到交点的线段，目的是把墙与墙之间的缝堵上。要紧的是：
#: ``graphCrune`` 的区域生长屏障就是 ``walls['segments']``（延长线也在里面），所以
#: **延长线直接决定候选房间面的粒度** —— 延长得越多，面越细，越接近训练分布。
#: 不设上界时，中线输入会把延长线一路推到合成的 ``pointsBdary`` 画布边框上。
#:
#: ⚠️ **这个值是量出来的，不是眼看的。** 早先曾据"墨迹占比"把上界收到 1.5，理由是
#: 作者的值 3 是针对 CubiCasa 墙带多边形边的、对中线过宽。那套视觉指标**误导了判断**：
#: 修好门窗槽位与后处理之后重测（39 张，同一份代码，只变这一个参数）：
#:
#:     k=1.5   n_sys 1181  count_ratio 0.616  coverage 0.414  one_to_one 0.302  mIoU 0.658
#:     k=3.0   n_sys 1528  count_ratio 0.798  coverage 0.470  one_to_one 0.330  mIoU 0.622
#:
#: k=3.0 在房间级口径上全面更好，只让 mIoU 掉 3.6pt（多出来的是精度较低的边缘轮廓）。
#: 区域级指标才是端到端的分母，而且 3.0 正是作者的原值，所以用 3.0。
#: ``0`` = 完全不做延长。
MAX_EXTEND_RATIO = 3.0


@contextlib.contextmanager
def _bounded_extensions(max_ratio):
    """在 ``extendCornerWall`` 期间把 ``calInsecPt`` 限制在 ``max_ratio`` 倍边长内。

    ``extendCornerWall`` 是从**它自己模块的全局名字**上解析 ``calInsecPt`` 的，所以要
    改的是那个已加载模块的属性，vendored submodule 本身不动。
    """
    from Utils import extendWall as _ew

    _real = _ew.calInsecPt

    def _bounded(a1, a2, b1, b2):
        ok, x, y, lam = _real(a1, a2, b1, b2)
        if ok and lam > max_ratio:
            return False, 0, 0, lam
        return ok, x, y, lam

    _ew.calInsecPt = _bounded
    try:
        yield
    finally:
        _ew.calInsecPt = _real


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def build_vertices_dict(walls_px, door_quads, window_quads, canvas_w, canvas_h):
    """Build the author's ``verticesDict``: ``{(x, y): [self_idx, nbr_idx, ...]}``.

    ``walls_px`` are 2-point segments (wall centrelines); openings are 4-corner
    quads.  Every polygon/segment contributes consecutive-corner adjacency, which
    is exactly what ``SVGParserCUBI.getWallShape`` produces from the CubiCasa
    ``<polygon>`` children.
    """
    vertices: dict[tuple[int, int], list[int]] = {}

    def add_edge(p, q):
        """Register an edge, assigning ids in first-seen order (the author's
        ``getWallShape`` returns ``{coord: [self_id, neighbour_id, ...]}``)."""
        kp = (int(round(p[0])), int(round(p[1])))
        kq = (int(round(q[0])), int(round(q[1])))
        if kp == kq:
            return
        if kp not in vertices:
            vertices[kp] = [len(vertices)]
        if kq not in vertices:
            vertices[kq] = [len(vertices)]
        ip, iq = vertices[kp][0], vertices[kq][0]
        if iq not in vertices[kp]:
            vertices[kp].append(iq)
        if ip not in vertices[kq]:
            vertices[kq].append(ip)

    for x1, y1, x2, y2 in walls_px:
        add_edge((x1, y1), (x2, y2))

    # NOTE: the quad corners participate in the PSLG so openings act as barriers.
    for quads in (door_quads, window_quads):
        for quad in quads:
            for i in range(len(quad)):
                add_edge(quad[i], quad[(i + 1) % len(quad)])

    # 4 canvas border corners + the border rectangle (author: pointsBdary)
    max_x, max_y = canvas_w - 1, canvas_h - 1
    corners = [(0, 0), (max_x, 0), (max_x, max_y), (0, max_y)]
    for i, pt in enumerate(corners):
        add_edge(pt, corners[(i + 1) % 4])
    return vertices


def open_ring(ring):
    """Drop shapely's closing duplicate so a rectangle becomes 4 corners.

    ``Polygon.exterior.coords`` repeats the first point at the end, so every
    entry of ``doors_px`` / ``windows_px`` has **five** points.  Without this,
    the ``len(ids) == 4`` test in :func:`quad_vertex_ids` never fires and *every*
    quad is dropped — which silently costs much more than the preview image:

    * ``p_doors`` / ``p_windows`` end up empty, so ``_genTriangleGraph`` emits
      **no door/window edges at all** (``segments_type`` only ever takes the
      wall values 0/1, versus ~14 % doors and ~17 % windows in the released
      dataset) — the GNN loses the very signal it merges regions with;
    * ``excludeVIdxes`` handed to :func:`extendCornerWall` is empty, so opening
      corners get extended like ordinary corners.
    """
    pts = [tuple(float(v) for v in p) for p in ring]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    return pts


def quad_vertex_ids(vertices_by_coord, quads):
    """Map quads to their vertex ids (as the author's pDoors/pWindows lists)."""
    out = []
    for quad in quads:
        ids = []
        for p in open_ring(quad):
            key = (int(round(p[0])), int(round(p[1])))
            if key in vertices_by_coord:
                ids.append(vertices_by_coord[key][0])
        if len(ids) == 4:
            out.append(ids)
    return out


def triangle_areas(vertices, triangles):
    """Shoelace area per triangle (replaces ``triangleCorrespondingLabel``)."""
    pts = np.asarray(vertices, dtype=np.float64)[np.asarray(triangles)]
    x, y = pts[:, :, 0], pts[:, :, 1]
    area = 0.5 * np.abs(
        x[:, 0] * (y[:, 1] - y[:, 2])
        + x[:, 1] * (y[:, 2] - y[:, 0])
        + x[:, 2] * (y[:, 0] - y[:, 1])
    )
    return area.reshape(-1, 1)


def vertex_coord_map(vertices_dict):
    """``{vertex_id: (x, y)}`` — the author's dict is keyed by coordinate."""
    return {v[0]: k for k, v in vertices_dict.items()}


# --------------------------------------------------------------------------- #
# the adapted ``worker()``
# --------------------------------------------------------------------------- #
def build_sample(spec):
    canvas_w, canvas_h = int(spec['canvas']['w']), int(spec['canvas']['h'])
    walls_px = spec['walls_px']
    door_quads = spec['doors_px']       # fed into the "pDoors" slot  (see header)
    window_quads = spec['windows_px']   # fed into the "pWindows" slot

    vertices_dict = build_vertices_dict(walls_px, window_quads, door_quads,
                                        canvas_w, canvas_h)
    coord_of = vertex_coord_map(vertices_dict)
    # ⚠️ 必须按**作者的槽位语义**填：作者把 ``<g id="Window">`` 塞进 ``primitiveDoors``、
    # ``<g id="Door">`` 塞进 ``primitiveWindows``（``SvgProcessing_CubiCasa.py:179-181``），
    # 所以模型学到的约定是 ``DOORTYPE(2)`` ↔ **窗**、``WINDOWTYPE(3)`` ↔ **门**。
    # 两个槽位放反，等于每次都喂错类型特征（窗当门、门当窗）。
    p_doors = quad_vertex_ids(vertices_dict, window_quads)   # pDoors 槽 == 窗
    p_windows = quad_vertex_ids(vertices_dict, door_quads)   # pWindows 槽 == 门
    excluded = [i for q in (p_doors + p_windows) for i in q]

    # ---- delaunayTriangulation (verbatim flow, image lookup removed) --------
    vertices, edge_index = isLineIntersection(vertices_dict, scaleCoeff=SCALE_COEFF)
    walls = dict(vertices=vertices, segments=edge_index)
    with _bounded_extensions(float(spec.get('max_extend_ratio', MAX_EXTEND_RATIO))):
        walls, extend_walls = extendCornerWall(
            walls, min(canvas_w - 1, canvas_h - 1), scaleCoeff=SCALE_COEFF,
            excludeVIdxes=excluded,
        )

    num_extend1_vs = len(walls['vertices'])
    vertices, edge_index = isLineIntersection(walls, scaleCoeff=1)
    walls = dict(vertices=vertices, segments=edge_index)
    for v_idx in range(num_extend1_vs, len(vertices)):
        for edge in edge_index:
            if edge[0] == v_idx or edge[1] == v_idx:
                extend_walls.append(edge)

    seg_walls = tr.triangulate(walls, 'p')

    # ---- labels/areas (author: triangleCorrespondingLabel) -----------------
    seg_walls['triangles_label'] = np.full(
        (len(seg_walls['triangles']), 1), float(SYNTHETIC_LABEL))
    seg_walls['triangles_area'] = triangle_areas(seg_walls['vertices'],
                                                 seg_walls['triangles'])

    # ---- triangle adjacency graph (author: _genTriangleGraph) --------------
    f_wall = [(min(*s), max(*s)) for s in seg_walls['segments']]
    t_edges, t_edge_attr, t_edge_type, nodes, node_attr, t_edge_dual, whole_edge_set = \
        _genTriangleGraph(seg_walls['vertices'], seg_walls['triangles'], f_wall,
                          extend_walls, p_doors, p_windows)

    fplan_veno = {
        'vertices': nodes, 'x': node_attr,
        'segments': t_edges, 'segment_attr': t_edge_attr,
        'segments_type': t_edge_type, 'scale_coeff': SCALE_COEFF,
        'segment_dual': t_edge_dual,
    }
    seg_walls = buildDualRelationship(segWalls=seg_walls, venoGraph=fplan_veno,
                                      edgeTriPairs=whole_edge_set)
    merge_seg_walls, merge_fplan_veno = graphCrune(seg_walls, fplan_veno, walls,
                                                   whole_edge_set)
    return {
        'entry': [merge_seg_walls, merge_fplan_veno],
        'walls': walls,
        'seg_walls': seg_walls,
        'p_doors': p_doors,
        'p_windows': p_windows,
        'vertices_dict': vertices_dict,
        'coord_of': coord_of,
        #: ``extendCornerWall`` 新加的封缝线段（索引对，指向 ``walls['vertices']``）。
        #: 它们相当于 CDT/RGP 的“虚拟封口边”：算法自己合成、用来把墙之间的缝堵上。
        #: 只用于可视化（导出到 triangles.npz），训练/推理不用。
        'extend_walls': extend_walls,
    }


# --------------------------------------------------------------------------- #
# image rendering (mirrors ImageProcessing_CubiCasa.worker)
# --------------------------------------------------------------------------- #
def render_image(result, canvas_w, canvas_h, out_png, img_size=IMG_SIZE):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from PIL import Image

    walls = result['walls']
    seg_walls = result['seg_walls']
    v_dict = result['vertices_dict']
    coord_of = result['coord_of']

    # ⚠️ ``walls`` / ``seg_walls`` 的坐标已被 ``isLineIntersection`` 放大过
    # ``SCALE_COEFF`` 倍（作者的设计），必须除回来。作者的 ``worker()`` 不设
    # ``xlim``/``ylim``，靠 matplotlib 自适应数据范围，所以倍数无所谓；这里显式
    # 钉死了像素视口，不除回来会把整张图推到画布外（只剩画布边框看得见）。
    # ``coord_of`` 来自未缩放的 ``vertices_dict``，本来就是像素坐标。
    def seg_pts(vertex_array, segment_list):
        va = np.asarray(vertex_array, dtype=float) / float(SCALE_COEFF)
        out = []
        for a, b in segment_list:
            out.append([va[int(a)], va[int(b)]])
        return out

    fig = plt.figure(figsize=(canvas_w / 100.0, canvas_h / 100.0), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, canvas_w)
    ax.set_ylim(canvas_h, 0)          # image-down, like the released renders
    ax.set_aspect('equal')
    ax.axis('off')

    # 红色必须**先画**：这是完整约束三角化的 segment 列表（发布版图片里有，
    # 公开脚本里没有）。作者的 worker 就是先铺底图再画门窗图元，所以黑色墙线
    # 和黑/蓝门窗四边形能压在上面；红色最后画会把它们全部盖掉，整张图变成纯红。
    ax.add_collection(LineCollection(
        seg_pts(seg_walls['vertices'], seg_walls['segments']),
        colors='red', linewidths=0.5, zorder=1))
    # black: wall PSLG after extension
    ax.add_collection(LineCollection(seg_pts(walls['vertices'], walls['segments']),
                                     colors='black', linewidths=0.5, zorder=2))
    # black: the "pDoors" slot == WINDOWS (author's swap)
    for quad in result['p_doors']:
        pts = np.array([coord_of[i] for i in quad] + [coord_of[quad[0]]], dtype=float)
        ax.plot(pts[:, 0], pts[:, 1], color='black', linewidth=0.5, zorder=2)
    # blue: the "pWindows" slot == DOORS
    for quad in result['p_windows']:
        pts = np.array([coord_of[i] for i in quad] + [coord_of[quad[0]]], dtype=float)
        ax.plot(pts[:, 0], pts[:, 1], color='blue', linewidth=0.5, zorder=3)

    fig.canvas.draw()
    try:
        raw = fig.canvas.tostring_rgb()
        img = Image.frombytes('RGB', fig.canvas.get_width_height(), raw)
    except AttributeError:                       # matplotlib >= 3.10
        img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)

    # letterbox to a square (the released set is 512x512 with white padding)
    w, h = img.size
    scale = float(img_size) / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    img = img.resize((nw, nh), Image.NEAREST)
    canvas = Image.new('RGB', (img_size, img_size), (255, 255, 255))
    canvas.paste(img, ((img_size - nw) // 2, (img_size - nh) // 2))
    canvas.save(out_png)
    return out_png


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True, help='JSON geometry spec')
    args = ap.parse_args()

    with open(args.spec, 'r', encoding='utf-8') as f:
        spec = json.load(f)

    sample_id = str(spec['sample_id'])
    canvas_w, canvas_h = int(spec['canvas']['w']), int(spec['canvas']['h'])
    dataset_dir = spec['dataset_dir']
    work_dir = spec['work_dir']
    split = spec.get('split', 'val')

    result = build_sample(spec)

    os.makedirs(dataset_dir, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)
    img_dir = os.path.join(dataset_dir, 'img_dir', split)
    os.makedirs(img_dir, exist_ok=True)

    pkl_path = os.path.join(dataset_dir, 'merge_%s_phase_V10.pkl' % split)
    with open(pkl_path, 'wb') as f:
        pickle.dump({sample_id: result['entry']}, f)

    txt_path = os.path.join(dataset_dir, '%s.txt' % split)
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('/cad2graph/%s/\n' % sample_id)

    png_path = os.path.join(img_dir, '%s.png' % sample_id)
    render_image(result, canvas_w, canvas_h, png_path)

    # the triangle table the merged pkl does not keep (needed by postprocess)
    merge2tri = result['entry'][1]['merge2tri']
    ext_segs = sorted({
        (int(min(int(s[0]), int(s[1]))), int(max(int(s[0]), int(s[1]))))
        for s in result.get('extend_walls', []) if int(s[0]) != int(s[1])
    })
    np.savez_compressed(
        os.path.join(work_dir, 'triangles.npz'),
        vertices=np.asarray(result['seg_walls']['vertices'], dtype=np.float64),
        triangles=np.asarray(result['seg_walls']['triangles'], dtype=np.int64),
        triangles_type=np.asarray(result['walls']['segments'], dtype=np.int64),
        # 延长线（封缝段）：索引指向上面这个 vertices 数组
        ext_segments=np.asarray(ext_segs, dtype=np.int64).reshape(-1, 2),
        scale_coeff=np.asarray([SCALE_COEFF], dtype=np.int64),
        canvas=np.asarray([[canvas_w, canvas_h]], dtype=np.int64),
        merge2tri_ids=np.asarray(sorted(merge2tri.keys()), dtype=np.int64),
        merge2tri_flat=np.concatenate([np.asarray(merge2tri[k], dtype=np.int64)
                                       for k in sorted(merge2tri.keys())]),
        merge2tri_sizes=np.asarray([len(merge2tri[k])
                                    for k in sorted(merge2tri.keys())],
                                   dtype=np.int64),
    )
    print(json.dumps({
        'sample_id': sample_id,
        'pkl': pkl_path,
        'txt': txt_path,
        'png': png_path,
        'n_regions': int(result['entry'][1]['vertices'].shape[0]),
        'n_triangles': int(len(result['seg_walls']['triangles'])),
        'n_extend_segments': int(len(ext_segs)),
        'work_dir': work_dir,
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
