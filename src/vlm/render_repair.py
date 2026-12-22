"""GT-free viewport repair for repository SVGs with distant residual primitives."""
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from svgpathtools import svg2paths2

from .media import CoordinateFrame, frame_for_path, _render_svg_fallback

RENDER_VERSION = 'dominant-component-v4'


def repair_svg(source, output_image, metadata_path):
    source = Path(source)
    paths, attrs, _ = svg2paths2(str(source))
    boxes = []
    for path, attr in zip(paths, attrs):
        if not path or attr.get('stroke') in {'none', 'transparent'}:
            continue
        xmin, xmax, ymin, ymax = path.bbox()
        boxes.append((xmin, ymin, xmax, ymax))
    boxes = np.asarray(boxes)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    original = frame_for_path(source)
    radius = max(original.view_width, original.view_height) * .01
    tree = cKDTree(centers)
    unseen = set(range(len(centers)))
    components = []
    while unseen:
        seed = min(unseen)
        unseen.remove(seed)
        component, stack = [seed], [seed]
        while stack:
            current = stack.pop()
            for neighbor in tree.query_ball_point(centers[current], radius):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
                    component.append(neighbor)
        components.append(component)
    component = max(components, key=len)
    fraction = len(component) / len(centers)
    sizes = sorted((len(c) for c in components), reverse=True)
    separation = sizes[0] / max(sizes[1] if len(sizes)>1 else 1, 1)
    use_component = fraction >= .60 or (fraction >= .25 and separation >= 1.2)
    selected_boxes = boxes[component] if use_component else boxes
    low = np.quantile(selected_boxes[:, :2], .01, axis=0)
    high = np.quantile(selected_boxes[:, 2:], .99, axis=0)
    span = np.maximum(high-low, 1e-5)
    # Restore complete nearby primitives (including low-frequency outer walls),
    # rather than clipping precisely at a point quantile.
    outer_low, outer_high = low-.20*span, high+.20*span
    retained = np.all(boxes[:, :2] >= outer_low, axis=1) & np.all(boxes[:, 2:] <= outer_high, axis=1)
    if retained.any():
        low, high = boxes[retained, :2].min(axis=0), boxes[retained, 2:].max(axis=0)
    pad = np.maximum(high-low, 1e-5)*.05
    low, high = low-pad, high+pad
    view = [float(low[0]), float(low[1]), float(high[0]-low[0]), float(high[1]-low[1])]
    png = _render_svg_fallback(source, view_override=view)
    Path(output_image).write_bytes(png)
    frame = CoordinateFrame('svg', *view, scale=original.scale,
                            drawing_y_reference=original.view_y+original.view_height)
    metadata = {'render_version': RENDER_VERSION, 'source': str(source),
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'image_sha256': hashlib.sha256(png).hexdigest(),
        'original_view': [original.view_x, original.view_y, original.view_width, original.view_height],
        'cropped_view': view, 'scale': original.scale,
        'drawing_y_reference': frame.drawing_y_reference,
        'primitive_count': len(boxes), 'dominant_component_fraction': fraction,
        'component_size_ratio': separation, 'used_dominant_component': use_component,
        'nearby_primitive_fraction': float(retained.mean()),
        'uses_gt': False}
    Path(metadata_path).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    return 'data:image/png;base64,'+base64.b64encode(png).decode('ascii'), frame, metadata
