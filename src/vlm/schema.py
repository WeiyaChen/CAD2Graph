"""Canonical VLM response schema adapters and JSON-LD construction."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from shapely.geometry import Polygon

from .media import CoordinateFrame

CONTEXT = {
    "bot": "https://w3id.org/bot#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "inst": "http://mythesis.org/instance/",
    "props": "http://mythesis.org/props/",
    "bldg": "http://mythesis.org/bldg/",
    "beo": "https://pi.pauwel.be/voc/buildingelement#",
    "geo": "http://www.opengis.net/ont/geosparql#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
}


def valid_normalized_polygon(raw: Any) -> list[tuple[float, float]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    points: list[tuple[float, float]] = []
    for point in raw:
        if not isinstance(point, Sequence) or len(point) < 2:
            return []
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError):
            return []
        points.append((min(1.0, max(0.0, x)), min(1.0, max(0.0, y))))
    if len(points) < 3:
        return []
    if points[0] != points[-1]:
        points.append(points[0])
    poly = Polygon(points)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.geom_type != "Polygon" or poly.area <= 1e-8:
        return []
    return [(float(x), float(y)) for x, y in poly.exterior.coords]


def payload_to_jsonld(payload: Mapping[str, Any], frame: CoordinateFrame) -> dict[str, Any]:
    graph: list[dict[str, Any]] = []
    spaces = payload.get("spaces") if isinstance(payload, Mapping) else []
    spaces = spaces if isinstance(spaces, list) else []
    valid_ids: set[str] = set()
    prepared: list[tuple[dict[str, Any], list[tuple[float, float]], Polygon]] = []
    for index, item in enumerate(spaces, start=1):
        if not isinstance(item, dict):
            continue
        normalized = valid_normalized_polygon(item.get("polygon"))
        if not normalized:
            continue
        coords = [frame.normalized_to_world(point) for point in normalized]
        poly = Polygon(coords)
        raw_id = str(item.get("id") or "Space_%03d" % index).replace("inst:", "")
        if raw_id in valid_ids:
            raw_id = "%s_%d" % (raw_id, index)
        valid_ids.add(raw_id)
        prepared.append((dict(item, id=raw_id), coords, poly))
    for item, _coords, poly in prepared:
        raw_id = item["id"]
        raw_types = item.get("types") or item.get("type") or []
        if isinstance(raw_types, str):
            raw_types = [raw_types]
        node_types = ["bot:Space"] + [
            value if str(value).startswith("bldg:") else "bldg:" + str(value)
            for value in raw_types if value
        ]
        neighbors = []
        for neighbor in item.get("neighbors") or []:
            neighbor = str(neighbor).replace("inst:", "")
            if neighbor in valid_ids and neighbor != raw_id:
                neighbors.append({"@id": "inst:" + neighbor})
        graph.append({
            "@id": "inst:" + raw_id,
            "@type": node_types,
            "geo:asWKT": {"@value": poly.wkt, "@type": "geo:wktLiteral"},
            "props:hasArea": round(poly.area / 1_000_000.0, 2) if frame.kind == "svg" else round(poly.area, 6),
            "props:coordinateFrame": "drawing-mm" if frame.kind == "svg" else "normalized-image",
            "bot:adjacentZone": neighbors,
            "bot:containsElement": [],
        })
    return {"@context": dict(CONTEXT), "@graph": graph}
