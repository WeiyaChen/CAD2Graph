"""Whole-floor recovery from CAD layers and the current drawing's upstream predictions."""

import copy
import numpy as np
import shapely as sh
from shapely.geometry import Polygon
from src.io.svg_loader import load_svg
from src.io.svg_parser import parse_svg_texts, _parse_coords, _transform_points
from src.config.labels import get_wall, get_door, get_window
from src.spatial.primitives import clean_lines
from src.spatial.classifiers.normalizers import DictionaryTextLabelNormalizer
from src.spatial.sagee.graph import _as_polygon
from src.topology.components import process_compound_instances
from src.topology.bot_builder import BotGraphGenerator
from .boundaries import tag, first, add_only, faces
from .partition import group, predict_partition
from .refinement import predict_corridors, adjacency_access
from .attributes import enrich_floor


def _spaces(graph):
    for node in graph["@graph"]:
        types = node.get("@type", [])
        if isinstance(types, str):
            types = [types]
        if "bot:Space" in types:
            geom = _as_polygon(node.get("geo:asWKT"))
            if geom is not None:
                yield geom, [t[5:] for t in types if t.startswith("bldg:")]


def _inputs(svg, elements, raw, css, mapping):
    def openings(name, types):
        instances = process_compound_instances(
            [e for e in elements if e.get("type") in types], target_category=name
        )
        return [Polygon(c.geometry) for c in instances if c.geometry]

    tree, primitives = load_svg(str(svg))
    scale = float(tree.getroot().get("scale"))
    texts = [
        (x["text"], tuple(x["coords"])) for x in parse_svg_texts(tree) if x.get("coords") is not None
    ]
    labels = DictionaryTextLabelNormalizer().normalize([t for t, _ in texts])
    ann = [(labels[t], p) for t, p in texts if labels.get(t)]
    labels.update(mapping or {})
    parts = []
    for elem in primitives:
        key = tag(elem.getparent().get("id") or "")
        if not key:
            continue
        pts = _transform_points(_parse_coords(elem, elem.tag.split("}")[-1]), scale)
        if pts is not None and len(pts) >= 2 and np.isfinite(pts).all():
            parts.append((key, np.array(pts), len(pts) > 4))
    prior = list(_spaces(css))
    evidence = []
    for x in css["@graph"]:
        if "bot:Element" in x.get("@type", []) and x.get("geo:asWKT"):
            w = x["geo:asWKT"]
            evidence.append(
                (x.get("rdfs:label", ""), sh.from_wkt(w if isinstance(w, str) else w["@value"]))
            )
    data = dict(
        source=svg,
        initial=[g for g, _ in _spaces(raw)],
        flash=[g for g, _ in prior],
        old=prior,
        ann=ann,
        notes=[(labels.get(t, "Unknown"), p, t) for t, p in texts],
        parts=parts,
        elems=evidence,
        walls=clean_lines([e for e in elements if e.get("type") in get_wall()]),
        doors=openings("Door", get_door()),
        windows=openings("Window", get_window()),
    )
    before, after = first(data)
    # Match WKT precision at the two proposal boundaries, without disk caches.
    before, after = ([sh.from_wkt(g.wkt) for g in batch] for batch in (before, after))
    proposed, _ = add_only(before, after, faces(data, close=300), data)
    data["pre"] = [sh.from_wkt(g.wkt) for g in proposed]
    return data


def recover_floor(svg, elements, raw, css, mapping=None):
    """Build the final graph without modifying the pre-split graph or running another model."""
    data = _inputs(svg, elements, raw, css, mapping)
    _, proposals = predict_partition(data)
    prior = [(sh.from_wkt(sh.to_wkt(g, rounding_precision=-1)), group(t)) for g, t in proposals]
    items = predict_corridors(data, prior)
    polys = [p for p, _ in items]
    labels = [t for _, t in items]
    edges = adjacency_access(data, polys, labels) if polys else set()
    adjacent = [set() for _ in polys]
    for i, j in edges:
        if not 0 <= i < j < len(items):
            raise ValueError("Invalid adjacency endpoints")
        adjacent[i].add(j)
        adjacent[j].add(i)
    graph = {
        "@context": BotGraphGenerator([], []).context,
        "@graph": [
            {
                "@id": f"inst:pred_{i}",
                "@type": ["bot:Space", "bldg:" + t],
                "geo:asWKT": sh.to_wkt(p, rounding_precision=-1),
                "bot:adjacentZone": [{"@id": f"inst:pred_{j}"} for j in sorted(adjacent[i])],
            }
            for i, (p, t) in enumerate(items)
        ],
    }
    components = [copy.deepcopy(x) for x in raw["@graph"] if "bot:Element" in x.get("@type", [])]
    for x in components:
        x.pop("bot:interfaceOf", None)
    return enrich_floor(graph, components, data)
