"""Read-only, input-only spatial evidence queries for a classification agent.

Coordinates and distances use mm; areas use square metres. The helper never
loads files, reference labels, model weights, or scoring data. Arbitrary node
attributes are deliberately not exposed. A caller may pass its own initial
predictions; these remain explicitly predictions, not observed evidence.
"""
from __future__ import annotations

from collections import Counter
import math
from collections.abc import Mapping

from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.errors import GEOSException
from shapely.wkt import loads as load_wkt

from ..domain import resolve_neighbors


def _geometry(value):
    try:
        if isinstance(value, BaseGeometry):
            geometry = value
        elif isinstance(value, Mapping):
            geometry = load_wkt(value.get('@value', ''))
        elif isinstance(value, str):
            geometry = load_wkt(value)
        else:
            geometry = Polygon(value)
        return geometry if not geometry.is_empty and geometry.is_valid else None
    except (ValueError, TypeError, AttributeError, GEOSException):
        return None


def _number(value, digits=3):
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return round(result, digits) if math.isfinite(result) else None


def _point(value):
    try:
        values = [_number(value[0]), _number(value[1])]
        return values if None not in values else None
    except (TypeError, IndexError):
        return None


class EvidenceTools:
    """Deterministic evidence views over the existing domain objects.

    ``nearby_texts`` includes all contained texts and at most eight outside
    texts within 1500 mm, with their other containing rooms identified. Door
    connections come from the existing interface records, not geometric guesses.
    ``neighbors`` returns complete one-hop local evidence without recursion.
    """

    KINDS = ('geometry', 'nearby_texts', 'components', 'neighbors')

    def __init__(self, contours, texts=(), components=(), adjacency=None,
                 initial_predictions=()):
        self.contours = {c.id: c for c in contours}
        self.polygons = {rid: _geometry(c.geometry) for rid, c in self.contours.items()}
        self.components = {c.uid: c for c in components}
        self.component_geometry = {uid: _geometry(c.geometry) for uid, c in self.components.items()}
        self.adjacency = {
            rid: sorted(set(resolve_neighbors(c, adjacency)))
            for rid, c in self.contours.items()
        }
        self.predictions = {rid: [] for rid in self.contours}
        for prediction in initial_predictions:
            if prediction.contour_id in self.predictions:
                self.predictions[prediction.contour_id].append({
                    'types': list(prediction.types), 'source': prediction.source})
        self.texts = []
        for index, annotation in enumerate(texts):
            xy = _point(annotation.point)
            if xy is None:
                continue
            p = Point(xy)
            self.texts.append({
                'evidence_id': f'text:{index:04d}',
                'text': str(annotation.raw_text), 'xy_mm': xy,
                'containing_rooms': sorted(rid for rid, poly in self.polygons.items()
                                           if poly is not None and poly.contains(p)),
            })
        self.door_pairs = {}
        for component in self.components.values():
            if component.category.lower() != 'door':
                continue
            refs = (component.properties.get('node') or {}).get('bot:interfaceOf', [])
            if isinstance(refs, (str, Mapping)):
                refs = [refs]
            ids = sorted({str(value) for ref in refs
                          if (value := ref.get('@id') if isinstance(ref, Mapping) else ref)})
            for i, first in enumerate(ids):
                for second in ids[i + 1:]:
                    self.door_pairs.setdefault(frozenset((first, second)), []).append(component.uid)

    def _contained_texts(self, rid):
        return [dict(t) for t in self.texts if rid in t['containing_rooms']]

    def _component_rows(self, rid):
        rows = []
        contour = self.contours[rid]
        polygon = self.polygons[rid]
        for uid in sorted(set(contour.elements)):
            component = self.components.get(uid)
            if component is None:
                continue
            geom = self.component_geometry[uid]
            center = geom.centroid if geom is not None else None
            rows.append({
                'evidence_id': uid, 'category': component.category,
                'type': component.specific_type or 'unknown',
                'centroid_mm': _point(center.coords[0]) if center is not None else None,
                'centroid_inside': bool(polygon.covers(center))
                if center is not None and polygon is not None else None,
            })
        return rows

    def _summary(self, rid):
        contour = self.contours[rid]
        polygon = self.polygons[rid]
        counts = Counter(c['type'] for c in self._component_rows(rid))
        return {
            'initial_predictions': self.predictions[rid],
            'area_sqm': _number(polygon.area / 1e6) if polygon is not None else _number(contour.area_sqm),
            'contained_texts': self._contained_texts(rid),
            'component_counts': dict(sorted(counts.items())),
            'neighbors': self.adjacency[rid],
        }

    def summary(self):
        return {rid: self._summary(rid) for rid in sorted(self.contours)}

    def _shape(self, rid):
        polygon = self.polygons[rid]
        if polygon is None:
            return {'evidence_id': f'{rid}:geometry', 'valid': False}
        rect = polygon.minimum_rotated_rectangle
        coords = list(rect.exterior.coords)
        lengths = sorted(Point(coords[i]).distance(Point(coords[i + 1])) for i in range(4))
        short, long = lengths[0], lengths[-1]
        return {
            'evidence_id': f'{rid}:geometry', 'valid': True,
            'area_sqm': _number(polygon.area / 1e6),
            'centroid_mm': _point(polygon.centroid.coords[0]),
            'bounds_mm': [_number(v) for v in polygon.bounds],
            'rotated_width_m': _number(short / 1000),
            'rotated_length_m': _number(long / 1000),
            'aspect_ratio': _number(long / short) if short else None,
            'compactness_4piA_over_P2': _number(4 * math.pi * polygon.area / polygon.length ** 2),
            'convexity_area_ratio': _number(polygon.area / polygon.convex_hull.area),
            'neighbor_count': len(self.adjacency[rid]),
        }

    def _nearby(self, rid):
        polygon = self.polygons[rid]
        if polygon is None:
            return {'error': 'invalid_room_geometry', 'texts': []}
        inside, outside = [], []
        for source in self.texts:
            point = Point(source['xy_mm'])
            distance = polygon.distance(point)
            row = dict(source, distance_to_polygon_mm=_number(distance),
                       distance_to_boundary_mm=_number(polygon.boundary.distance(point)),
                       inside=rid in source['containing_rooms'])
            if row['inside']:
                inside.append(row)
            elif distance <= 1500:
                outside.append(row)
        outside.sort(key=lambda row: (row['distance_to_polygon_mm'], row['evidence_id']))
        return {'outside_radius_mm': 1500, 'outside_limit': 8,
                'outside_total_in_radius': len(outside), 'texts': inside + outside[:8]}

    def _neighbors(self, rid):
        rows = []
        for neighbor in self.adjacency[rid]:
            pair = frozenset((rid, neighbor))
            row = {'id': neighbor, 'connected_by_door': pair in self.door_pairs,
                   'door_evidence_ids': sorted(self.door_pairs.get(pair, []))}
            if neighbor in self.contours:
                row.update(self._summary(neighbor))
                row['geometry'] = self._shape(neighbor)
                row['components'] = self._component_rows(neighbor)
            else:
                row['error'] = 'neighbor_not_in_input'
            rows.append(row)
        return rows

    def query(self, room_ids, kinds=KINDS):
        if isinstance(room_ids, str):
            room_ids = [room_ids]
        if isinstance(kinds, str):
            kinds = [kinds]
        kinds = list(dict.fromkeys(kinds))
        unknown = set(kinds) - set(self.KINDS)
        if unknown:
            raise ValueError(f'Unknown evidence kinds: {sorted(unknown)}')
        result = {}
        handlers = {'geometry': self._shape, 'nearby_texts': self._nearby,
                    'components': self._component_rows, 'neighbors': self._neighbors}
        for rid in dict.fromkeys(room_ids):
            if rid not in self.contours:
                result[rid] = {'error': 'room_not_in_input'}
            else:
                result[rid] = {kind: handlers[kind](rid) for kind in kinds}
        return result
