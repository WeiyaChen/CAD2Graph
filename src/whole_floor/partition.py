"""Recover and label enclosures from detected boundaries and native CAD layers."""

import numpy as np
import shapely as sh
from shapely.geometry import Point, Polygon, LineString
import cv2, re


def material(d, mode="all"):
    items = d["parts"]
    return [
        p
        for k, p, a in items
        if k in ["wall", "rail", "opening"] and not (mode == "straight" and k == "opening" and a)
    ]


def components(lines, span=1060, px=30, axis=False, fused=None):
    if not lines:
        return []
    v = np.vstack(lines)
    lo = v.min(0) - 2000
    hi = v.max(0) + 2000
    if max(hi - lo) > 95000:
        center = np.median(v, 0)
        lines = [p for p in lines if abs(p - center).max() < 55000]
        if not lines:
            return []
        v = np.vstack(lines)
        lo = v.min(0) - 2000
        hi = v.max(0) + 2000
    mask = np.zeros(tuple(np.ceil((hi - lo) / px).astype(int)[::-1]), np.uint8)
    arr = [np.rint((p - lo) / px).astype("int32") for p in lines]
    cv2.polylines(mask, arr, False, 255, thickness=1)
    if span:
        size = 2 * round(span / (2 * px)) + 1
        if axis:
            hx = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, size), np.uint8))
            hy = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, 1), np.uint8))
            mask = hx | hy
        else:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    if fused:
        fused(mask, lo, px)
    rings, h = cv2.findContours(255 - mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    result = []

    def poly(r):
        return cv2.approxPolyDP(r, 1.2, True).reshape(-1, 2) * px + lo

    for i, r in enumerate(rings):
        if h[0, i, 3] != -1 or cv2.contourArea(r) * px * px < 300000 or cv2.boundingRect(r)[0] == 0:
            continue
        outer = poly(r)
        if len(outer) < 3:
            continue
        holes = []
        j = h[0, i, 2]
        while j >= 0:
            q = poly(rings[j])
            if len(q) >= 3 and cv2.contourArea(rings[j]) * px * px > 360000:
                holes.append(q)
            j = h[0, j, 0]
        g = Polygon(outer, holes)
        if not g.is_valid:
            g = g.buffer(0)
        for p in sh.get_parts(g):
            if valid(p):
                result.append(p)
    return result


def valid(p, area=0.65):
    return (
        p.geom_type == "Polygon"
        and p.area >= area * 1e6
        and 4 * np.pi * p.area > 0.08 * p.length**2
        and p.area / p.convex_hull.area > 0.24
        and not p.buffer(-250).is_empty
    )


def fuse(a, b, limit=0.15):
    if not b:
        return a
    pool = list(a)
    for g in sorted(b, key=lambda p: p.area, reverse=True):
        if not g.is_valid:
            g = g.buffer(0)
        if not valid(g):
            continue
        hits = np.flatnonzero(sh.intersects(pool, g))
        if len(hits):
            ov = sh.union_all([pool[i] for i in hits])
            if g.intersection(ov).area > g.area * limit:
                continue
            g = g.difference(ov)
            if not valid(g):
                continue
        pool.append(g)
    return pool


def clean(d):
    return [(k, Point(pt)) for k, pt, s in d["notes"] if k not in ["Unknown", "Entrance"]]


def split_text(poly, anchors):
    if len(anchors) < 2:
        return [(poly, anchors)]
    seeds = []
    for k, pt in anchors:
        if all(pt.distance(q) > 400 and (k != l or pt.distance(q) > 1600) for l, q in seeds):
            seeds.append((k, pt))
    if len(seeds) <= 1:
        return [(poly, seeds)]
    cells = sh.voronoi_polygons(
        sh.MultiPoint([q for l, q in seeds]), extend_to=poly.envelope, ordered=True
    )
    out = []
    for x, seed in zip(cells.geoms, seeds):
        p = x.intersection(poly)
        if p.geom_type != "Polygon":
            p = next((a for a in sh.get_parts(p) if a.contains(seed[1])), None)
        if p is not None and p.area >= 4e5:
            out.append((p, [seed]))
    return out if len(out) > 1 and sum(x.area for x, _ in out) > 0.96 * poly.area else [(poly, seeds)]


class Classify:
    def __init__(self, d):
        self.d = d
        self.old = [(p, t[0]) for p, t in d["old"] if t and t[0] not in ["Unknown", "Entrance"]]
        self.elems = [
            (t, p.centroid)
            for t, p in d["elems"]
            if t in ["elevator", "stairs", "bed", "toilet", "gas stove", "sofa", "bath", "bath tub"]
        ]
        self.stair = [Point(p.mean(axis=0)) for k, p, a in d["parts"] if k == "stairs"]
        self.ref = sh.STRtree([g for g, _ in self.old])

    def label(self, p, tags):
        if tags:
            return tags[0][0]
        v = [t for t, c in self.elems if p.contains(c)]
        if "elevator" in v:
            return "ElevatorShaft"
        if "stairs" in v:
            return "Stairwell"
        a = p.area / 1e6
        step = sum(p.contains(pt) for pt in self.stair)
        if step >= 5 and a >= 6:
            return "Stairwell"
        if step >= 1 and 2 < a < 6:
            return "ElevatorShaft"
        best = 0.35
        label = None
        for i in self.ref.query(p):
            q, k = self.old[i]
            inter = q.intersection(p).area
            value = inter / (p.area + q.area - inter)
            if value > best:
                best = value
                label = k
        if label:
            return label
        for clue, t in [
            ("bed", "Bedroom"),
            ("toilet", "Bathroom"),
            ("bath", "Bathroom"),
            ("bath tub", "Bathroom"),
            ("gas stove", "Kitchen"),
            ("sofa", "LivingRoom"),
        ]:
            if clue in v:
                return t
        if a < 2.4:
            return "EquipmentRoom"
        if 2.4 <= a < 5.8 and p.area / p.envelope.area > 0.9 and p.length**2 / p.area < 17:
            return "ElevatorShaft"
        return "Corridor"


def label_all(geo, d, cls=Classify, notes=clean, splitter=split_text):
    classify = cls(d)
    ann = notes(d)
    post = []
    for p in geo:
        tags = [(t, q) for t, q in ann if p.contains(q)]
        for q, hits in splitter(p, tags):
            post.append((q, classify.label(q, hits)))
    return geo, post


def normalized(d):
    out = []
    for k, pt, s in d["notes"]:
        if re.search("电梯厅|前室|门厅|玄关", s):
            k = "Corridor"
        elif re.fullmatch("强电|弱电|管道?井|暖井|水暖", s):
            k = "EquipmentRoom"
        elif s == "花池":
            k = "Garden"
        if k not in ("Unknown", "Entrance"):
            out.append((k, Point(pt)))
    return out


def small_components(lines, span=1060, px=30, axis=False, fused=None):
    if not lines:
        return []
    v = np.vstack(lines)
    lo = v.min(0) - 2000
    hi = v.max(0) + 2000
    if max(hi - lo) > 95000:
        center = np.median(v, 0)
        lines = [p for p in lines if abs(p - center).max() < 55000]
        if not lines:
            return []
        v = np.vstack(lines)
        lo = v.min(0) - 2000
        hi = v.max(0) + 2000
    mask = np.zeros(tuple(np.ceil((hi - lo) / px).astype(int)[::-1]), np.uint8)
    arr = [np.rint((p - lo) / px).astype("int32") for p in lines]
    cv2.polylines(mask, arr, False, 255, thickness=1)
    if span:
        size = 2 * round(span / (2 * px)) + 1
        if axis:
            hx = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, size), np.uint8))
            hy = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, 1), np.uint8))
            mask = hx | hy
        else:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    if fused:
        fused(mask, lo, px)
    rings, h = cv2.findContours(255 - mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    result = []

    def poly(r):
        return cv2.approxPolyDP(r, 1.2, True).reshape(-1, 2) * px + lo

    for i, r in enumerate(rings):
        if h[0, i, 3] != -1 or cv2.contourArea(r) * px * px < 210000 or cv2.boundingRect(r)[0] == 0:
            continue
        outer = poly(r)
        if len(outer) < 3:
            continue
        holes = []
        j = h[0, i, 2]
        while j >= 0:
            q = poly(rings[j])
            if len(q) >= 3 and cv2.contourArea(rings[j]) * px * px > 360000:
                holes.append(q)
            j = h[0, j, 0]
        g = Polygon(outer, holes)
        if not g.is_valid:
            g = g.buffer(0)
        for p in sh.get_parts(g):
            if p.geom_type == "Polygon" and p.area > 210000 and not p.buffer(-140).is_empty:
                result.append(p)
    return result


def initial(d):
    a = components(material(d, "straight"), 1120, axis=True)
    a = fuse(a, components(material(d), 360), 0.28)
    return fuse(a, d["pre"], 0.35)


def gaps(pool, extras, ann):
    out = list(pool)
    for p in extras:
        if p.area > 1.2e8:
            continue
        hits = np.flatnonzero(sh.intersects(out, p))
        if len(hits):
            oc = sh.union_all([out[i] for i in hits])
            if p.intersection(oc).area > 0.3 * p.area:
                continue
            p = p.difference(oc)
        for g in sh.get_parts(p):
            if g.geom_type != "Polygon" or g.area < 210000 or g.buffer(-145).is_empty:
                continue
            marked = any(g.contains(q) for _, q in ann)
            if not marked and g.area < 1.7e6:
                if g.area / g.envelope.area < 0.77 or g.buffer(-185).is_empty:
                    continue
            if marked or g.area < 1.7e6 or valid(g):
                out.append(g)
    return out


def recover(d):
    pool = initial(d)
    ann = normalized(d)
    pool = gaps(pool, small_components(material(d, "straight"), 180, px=25), ann)
    return pool


class Evidence(Classify):
    def __init__(self, d):
        super().__init__(d)
        self.notes = normalized(d)
        self.core = [(t, g) for t, g in d["elems"] if t in ("stairs", "elevator")]

    def label(self, p, tags):
        if tags:
            return tags[0][0]
        a = p.area / 1e6
        close = [(p.distance(c), k) for k, c in self.notes if p.distance(c) < 280]
        if close:
            return min(close)[1]
        for t, g in self.core:
            if p.intersects(g) and p.intersection(g).area > 0.28 * min(g.area, p.area):
                if t == "stairs":
                    return "Stairwell"
                if a < 8:
                    return "ElevatorShaft"
        v = super().label(p, [])
        if v == "ElevatorShaft" and a > 8:
            return "Corridor"
        if v == "EquipmentRoom" and a >= 1.6 and p.area / p.envelope.area < 0.8:
            return "Corridor"
        return v


def segments(d):
    out = [
        p
        for k, p, curved in d["parts"]
        if k in ("wall", "rail", "opening", "sight") and not (k == "opening" and curved)
    ]
    out += [np.array(w.coords)[:, :2] for w in d["walls"]]
    if not out:
        return np.empty((0, 2, 2))
    a = np.vstack([np.stack((x[1:], x[:-1]), axis=1) for x in out])
    return a[np.linalg.norm(a[:, 1] - a[:, 0], axis=1) > 180]


def span_guess(k):
    return {
        "Balcony": (1400, 3300),
        "Garden": (1300, 3000),
        "Bedroom": (3000, 3600),
        "Kitchen": (1800, 2900),
        "Bathroom": (1700, 2200),
        "LivingRoom": (3700, 4400),
        "DiningRoom": (2600, 3200),
        "Corridor": (1200, 3100),
        "PublicCorridor": (1700, 3900),
        "StorageRoom": (750, 1700),
        "EquipmentRoom": (700, 1200),
        "VentilationRoom": (700, 1100),
    }.get(k, (2000, 2700))


def estimate(q, k, segs):
    xy = np.array([q.x, q.y])
    near = segs - xy
    near = near[np.all((near.min(1) < 6000) & (near.max(1) > -6000), axis=1)]
    if not len(near):
        return
    a, b = span_guess(k)
    dist = np.full((2, 2), np.nan)
    for axis in (0, 1):
        perp = 1 - axis
        lo, hi = near[:, :, perp].min(1), near[:, :, perp].max(1)
        vals = [[], []]
        for dy in [0, -0.16 * a, 0.16 * a, -0.26 * a, 0.26 * a]:
            s = near[(lo <= dy) & (hi > dy)]
            if not len(s):
                continue
            fac = (dy - s[:, 0, perp]) / (s[:, 1, perp] - s[:, 0, perp])
            xs = s[:, 0, axis] + fac * (s[:, 1, axis] - s[:, 0, axis])
            for j, sign in enumerate((-1, 1)):
                v = xs * sign
                v = v[(v > max(120, a * 0.125)) & (v < b * 1.12)]
                if len(v):
                    vals[j].append(v.min())
        for j, v in enumerate(vals):
            if len(v) >= 2:
                dist[axis, j] = np.median(v)
    support = np.isfinite(dist).sum()
    if support < 2:
        return
    # Use the nearest measured opposed span to orient the fallback dimension.
    span = np.nansum(dist, axis=1) / np.maximum(1, np.isfinite(dist).sum(1)) * 2
    if span.min() == 0:
        short = np.argmin(abs(span - a) + (span == 0) * abs(span.max() - b))
    else:
        short = span.argmin()
    for i, w in enumerate((a, b) if short == 0 else (b, a)):
        pair = dist[i]
        if np.isnan(pair).all():
            pair[:] = w / 2
        elif np.isnan(pair).any():
            pair[np.isnan(pair)] = max(0.26 * w, w - np.nansum(pair))
        if pair.sum() > w * 1.85:
            pair[:] = np.minimum(pair, 0.73 * w)
    return sh.box(*(xy - dist[:, 0]), *(xy + dist[:, 1])), int(support)


def complete(d, pool):
    ann = normalized(d)
    segs = segments(d)
    if not len(segs):
        return pool
    lo = segs.min((0, 1)) - 2700
    hi = segs.max((0, 1)) + 2700
    new = []
    for k, q in ann:
        if not (lo[0] < q.x < hi[0] and lo[1] < q.y < hi[1]):
            continue
        if pool and sh.distance(pool, q).min() < 115:
            continue
        got = estimate(q, k, segs)
        if got:
            new.append((*got, q))
    out = list(pool)
    for p, count, q in sorted(new, key=lambda x: (-x[1], x[0].area)):
        js = np.flatnonzero(sh.intersects(out, p))
        if len(js):
            cut = p.difference(sh.union_all([out[j] for j in js]))
            g = next((a for a in sh.get_parts(cut) if a.contains(q)), None)
            if g is None or g.area < 0.24 * p.area:
                continue
            p = g
        if p.geom_type == "Polygon" and p.area > 2.2e5 and not p.buffer(-140).is_empty:
            out.append(p)
    return out


def swings(d):
    # Test both possible positions of the open leaf using the radial
    # strokes and support at the opposite jamb.
    op = [LineString(a) for k, a, z in d["parts"] if k == "opening" and not z]
    wall = [LineString(a) for k, a, z in d["parts"] if k == "wall"]
    ot = sh.STRtree(op)
    wt = sh.STRtree(wall)
    found = []
    for k, x, curved in d["parts"]:
        if k != "opening" or not curved or len(x) < 6:
            continue
        a, b, c = x[0], x[len(x) // 2], x[-1]
        try:
            o = np.linalg.solve(2 * np.array([a - b, c - b]), [a @ a - b @ b, c @ c - b @ b])
        except np.linalg.LinAlgError:
            continue
        r = np.linalg.norm(a - o)
        if not 380 < r < 1670 or np.max(abs(np.linalg.norm(x - o, axis=1) - r)) > 18:
            continue
        if not 0.8 < np.linalg.norm(a - c) / r < 1.8:
            continue

        def leafscore(v):
            segment = LineString([o, v])
            zone = segment.buffer(58, cap_style="flat")
            ids = ot.query(zone, predicate="intersects")
            support = max((op[j].intersection(zone).length for j in ids), default=0.0)
            jamb = 0.0 if not wall else max(0, 1 - wall[wt.nearest(Point(v))].distance(Point(v)) / 300)
            return support / r - 0.75 * jamb

        u, v = (a, c) if leafscore(a) > leafscore(c) else (c, a)
        e = (v - o) / r
        # Direction normal to the threshold pointing into the swing.
        normal = np.array([-e[1], e[0]])
        if normal @ (u - o) < 0:
            normal = -normal
        mid = (o + v) * 0.5
        if any(np.linalg.norm(mid - m) < 90 for m, _, _, _ in found):
            continue
        found.append((mid, e, normal, r))
    return found


def support(d):
    return tuple(
        sh.STRtree([LineString(a) for k, a, r in d["parts"] if k == cat]) for cat in ["wall", "opening"]
    )


def strength(tree, poly, r=95):
    near = poly.buffer(r)
    ids = tree.query(near, predicate="intersects")
    return (
        sh.length(sh.intersection(tree.geometries[ids], near)).sum() / poly.length if len(ids) else 0.0
    )


def group(t):
    if t in ["PublicCorridor", "MainCorridor", "SecondaryCorridor"]:
        return "Corridor"
    if t in ["VentilationRoom", "WaterRoom", "ElectricalRoom"]:
        return "EquipmentRoom"
    if t == "SunRoom":
        return "Balcony"
    return t


class Context(Evidence):
    def __init__(self, d):
        super().__init__(d)
        self.wt, self.ot = support(d)

    def label(self, p, tags):
        v = super().label(p, tags)
        if tags or v not in ("EquipmentRoom", "Corridor", "ElevatorShaft"):
            return v
        if v == "EquipmentRoom" and strength(self.wt, p) < 0.66:
            for j in self.ref.query(p):
                g, k = self.old[j]
                if g.contains(p.centroid) and g.area > p.area * 1.6:
                    return k
            # Propagate nearby room labels through free space only.
            candidates = sorted(
                ((c.distance(p), k, c) for k, c in self.notes if c.distance(p) < 1900),
                key=lambda x: x[0],
            )
            for dist, t, c in candidates:
                ray = LineString([p.representative_point(), c])
                if not len(self.wt.query(ray, predicate="intersects")):
                    return t
            return "Corridor"
        return v


def links(d, ps, types):
    labels = list(map(group, types))
    portals = swings(d)
    edges = set()
    tree = sh.STRtree(ps)

    def add(a, b):
        if a is not None and b is not None and a != b:
            edges.add(tuple(sorted((int(a), int(b)))))

    # Cast strips normal to a closed leaf from both sides of the jamb.
    for m, e, u, r in portals:
        hits = []
        for side in (-1, 1):
            reach = 1350 if side == 1 else 940
            strip = LineString([m + u * side * 65, m + u * side * reach]).buffer(
                0.23 * r, cap_style="flat"
            )
            score = []
            for j in tree.query(strip, predicate="intersects"):
                g = ps[j]
                s = strip.intersection(g).area / strip.area
                if s < 0.035:
                    continue
                s += 0.31 * max(0.0, 1 - g.distance(Point(m)) / 680)
                if labels[j] == "EquipmentRoom" and r >= 730:
                    s *= 0.56
                score.append((s, int(j)))
            hits.append(max(score)[1] if score else None)
        add(*hits)
    # Use detected door rectangles for openings without a swing symbol.
    for door in d["doors"]:
        q = door.centroid
        if any(q.distance(Point(m)) < 800 for m, _, _, _ in portals):
            continue
        dist = []
        for j in tree.query(door, predicate="dwithin", distance=385):
            overlap = door.buffer(215).intersection(ps[j]).area
            dist.append((q.distance(ps[j]) - 0.0002 * overlap, int(j)))
        if len(dist) >= 2:
            ab = sorted(dist)[:2]
            add(ab[0][1], ab[1][1])
    # Open-plan subdivisions and close facing rooms with an open route.
    wall, op = support(d)
    a, b = tree.query(ps, predicate="dwithin", distance=385)
    for i, j in zip(a, b):
        if i >= j:
            continue
        p, q = ps[i], ps[j]
        l, t = labels[i], labels[j]
        gap = p.distance(q)
        if gap < 2 and p.buffer(3).intersection(q.boundary).length > 270:
            add(i, j)
            continue
        pair = {l, t}
        hall = "Corridor" in pair
        outdoor = "Balcony" in pair or "Garden" in pair
        connected = pair <= {"LivingRoom", "DiningRoom", "Kitchen", "Corridor", "Garden"}
        shaft = hall and bool(pair & {"Stairwell", "ElevatorShaft", "EquipmentRoom"})
        if not (outdoor or hall or connected):
            continue
        contact = p.buffer(gap + 65).intersection(q.boundary)
        if contact.length < 440:
            continue
        if shaft and gap <= 320:
            add(i, j)
            continue
        if (
            (outdoor and bool(pair & {"LivingRoom", "Bedroom", "Kitchen", "DiningRoom"}))
            or connected
            or hall
        ):
            zone = contact.buffer(gap + 100)
            blocks = wall.query(zone, predicate="intersects")
            windows = op.query(zone, predicate="intersects")
            thick = sh.length(sh.intersection(wall.geometries[blocks], zone)).sum() / contact.length
            if gap < 120 and thick < 0.68:
                add(i, j)
            elif outdoor and len(windows) and gap < 340 and not hall:
                add(i, j)
            elif connected and thick < 1.48 and gap <= 310:
                add(i, j)
    return edges


def lift_cars(d):
    diags = []
    for k, p, _ in d["parts"]:
        if k != "stairs" or len(p) != 2:
            continue
        span = np.ptp(p, 0)
        if span.min() < 930 or span.max() > 2320:
            continue
        diags.append((p.mean(0), span, np.sign(np.prod(p[1] - p[0]))))
    lifts = []
    for i, (m, span, s) in enumerate(diags):
        if any(
            t != s and np.linalg.norm(o - m) < 90 and abs(ext - span).max() < 140
            for o, ext, t in diags[:i]
        ):
            lifts.append(Point(m))
    for k, g in d["elems"]:
        if k == "elevator" and 1.1e6 < g.area < 5.5e6 and all(g.distance(c) > 200 for c in lifts):
            lifts.append(g.centroid)
    return lifts


def carve_lifts(pool, d):
    out = list(pool)
    centers = lift_cars(d)
    for c in centers:
        search = sh.box(c.x - 1050, c.y - 1050, c.x + 1050, c.y + 1050)
        hits = [j for j, p in enumerate(out) if p.intersects(search)]
        dominant = next((out[j] for j in hits if out[j].covers(c)), None)
        if (
            dominant is not None
            and 2.45e6 < dominant.area < 6.65e6
            and dominant.area / dominant.envelope.area > 0.7
        ):
            continue
        new = []
        for j in hits:
            g = out[j]
            if search.intersection(g).area < 0.01 * g.area and g.area < 3e6:
                continue
            for part in sh.get_parts(g.difference(search)):
                if part.geom_type == "Polygon" and part.area > 2.8e5 and not part.buffer(-150).is_empty:
                    new.append(part)
        out = [
            g
            for j, g in enumerate(out)
            if j not in hits or (g.area < 3e6 and search.intersection(g).area < 0.01 * g.area)
        ]
        if out:
            cut = search.difference(sh.union_all([a for a in out if a.intersects(search)]))
            search = next((g for g in sh.get_parts(cut) if g.contains(c)), search)
        out.extend(new + [search])
    return out


def supplements(pool, d):
    wt, ot = support(d)
    ann = normalized(d)
    filtered = []
    for p in pool:
        if p.area < 2.6e6 and not any(p.contains(c) for _, c in ann):
            w = strength(wt, p)
            if w < 0.77 and strength(ot, p) > 0.49:
                if not (p.area > 0.67e6 and (w > 0.42 or any(p.distance(q) < 380 for _, q in ann))):
                    continue
        filtered.append(p)
    # Recover elongated rooms where the longer closing operation bridged the two walls.
    slim = small_components(material(d, "straight"), 720, px=30, axis=True)
    for g in slim:
        if not 0.55e6 < g.area < 32e6:
            continue
        touching = np.flatnonzero(sh.intersects(filtered, g))
        remain = g.difference(sh.union_all([filtered[j] for j in touching]))
        for p in sh.get_parts(remain):
            if (
                p.geom_type != "Polygon"
                or p.area < 0.55e6
                or p.area < g.area * 0.38
                or p.buffer(-240).is_empty
            ):
                continue
            w = strength(wt, p)
            if w > 0.5 and strength(ot, p) < 0.5 and p.area / p.envelope.area > 0.47:
                filtered.append(p)
    return filtered


class Core(Context):
    def __init__(self, d):
        super().__init__(d)
        self.lifts = lift_cars(d)
        self.treads = [
            Point(x.mean(0))
            for k, x, _ in d["parts"]
            if k == "stairs"
            and len(x) == 2
            and 650 < np.ptp(x, 0).max() < 3000
            and np.ptp(x, 0).min() < 40
        ]
        self.steps = sh.STRtree(self.treads)

    def label(self, p, tags):
        if p.area < 7.2e6 and any(p.covers(c) for c in self.lifts):
            return "ElevatorShaft"
        if tags:
            return tags[0][0]
        a = p.area / 1e6
        if a > 2.3 and len(self.steps.query(p, predicate="contains")) >= 5:
            return "Stairwell"
        v = super().label(p, [])
        if a < 1.85 and v in [
            "Bathroom",
            "Bedroom",
            "Kitchen",
            "Corridor",
            "EquipmentRoom",
            "ElevatorShaft",
        ]:
            if any(p.distance(q) < 290 for _, q in self.notes):
                return v
            if any(p.contains(c) for t, c in self.elems if t in ("toilet", "bath", "gas stove")):
                return v
            if strength(self.wt, p) < 0.6 and strength(self.ot, p) < 0.32:
                return "Corridor"
        if v == "ElevatorShaft" and a > 5.8:
            return "Corridor"
        return v


def predict_partition(d):
    pool = complete(d, recover(d))
    pool = carve_lifts(supplements(pool, d), d)
    return label_all(pool, d, cls=Core, notes=normalized)


def adjacency_partition(d, ps, types):
    base = links(d, ps, types)
    labs = list(map(group, types))
    tree = sh.STRtree(ps)
    arcs = swings(d)
    pivots = [Point(m) for m, e, u, r in arcs]
    doors = list(d["doors"])
    win = list(d["windows"])

    def separation(gs):
        return sh.distance(np.array(ps, dtype=object)[:, None], np.array(gs, dtype=object)[None, :])

    sw, dt, wt = map(separation, [pivots, doors, win])

    def closest(mat, i, j):
        return np.min(mat[i] + mat[j], initial=100000.0)

    edges = set()
    wall, op = support(d)
    # Suppress connections across windows and prefer the best facing lobby.
    for i, j in base:
        pair = {labs[i], labs[j]}
        residual = min(closest(sw, i, j), closest(dt, i, j))
        if pair & {"Balcony", "Garden"} and pair & {"Bedroom", "Kitchen", "DiningRoom", "LivingRoom"}:
            if residual > 480 and closest(wt, i, j) < 270:
                continue
            if residual > 580 and "LivingRoom" not in pair and pair != {"Balcony", "Kitchen"}:
                if ps[i].distance(ps[j]) > 220 or ("Garden" in pair and "Bedroom" not in pair):
                    continue
        if pair in ({"Bedroom", "DiningRoom"}, {"Bedroom", "LivingRoom"}) and residual > 430:
            continue
        if "EquipmentRoom" in pair and "Corridor" in pair and residual > 580:
            h = i if labs[i] == "Corridor" else j
            if ps[h].area < 1.7e6:
                continue
        edges.add((i, j))
    # Collect incident rooms along the actual opening with a tolerance for misaligned masks.
    for ix, (m, e, v, r) in enumerate(arcs):
        near = np.flatnonzero(sw[:, ix] < 1290)
        rooms = []
        for j in near:
            poly = ps[j]
            for side in [-1, 1]:
                bar = LineString([m + side * v * 95, m + side * v * 1230]).buffer(
                    r * 0.36, cap_style="flat"
                )
                hit = bar.intersection(poly).area / bar.area
                if hit < 0.05:
                    continue
                cost = sw[j, ix] / 1100 - hit
                if labs[j] == "EquipmentRoom" and r > 720:
                    cost += 0.52
                rooms.append((cost, int(j), side))
        a = min((t for t in rooms if t[2] < 0), default=None)
        b = min((t for t in rooms if t[2] > 0), default=None)
        if a and b and a[1] != b[1] and a[0] + b[0] < 0.45:
            edges.add(tuple(sorted((a[1], b[1]))))
    # Match fallback door detections on both sides and repair missing access to private rooms.
    for ix, g in enumerate(doors):
        if g.area > 6.5e6:
            continue
        js = np.flatnonzero(dt[:, ix] < 435)
        if len(js) < 2:
            continue

        def weight(j):
            return ps[j].distance(g.centroid) - 0.00016 * g.buffer(260).intersection(ps[j]).area

        i, j = sorted(js, key=weight)[:2]
        if (
            i != j
            and labs[i] != labs[j]
            and not ({labs[i], labs[j]} & {"EquipmentRoom", "ElevatorShaft"})
            and dt[i, ix] + dt[j, ix] < 490
        ):
            edges.add(tuple(sorted((int(i), int(j)))))
    # Select one circulation edge per shaft, ranked by facing length and door evidence.
    for i, p in enumerate(ps):
        if labs[i] not in (
            "EquipmentRoom",
            "ElevatorShaft",
            "Bathroom",
            "Cloakroom",
            "Bedroom",
            "StudyRoom",
            "Stairwell",
            "Corridor",
        ):
            continue
        options = []
        for j in tree.query(p, predicate="dwithin", distance=590):
            if i == j:
                continue
            j = int(j)
            q = ps[j]
            a = labs[i]
            b = labs[j]
            pair = {a, b}
            gap = p.distance(q)
            k = tuple(sorted((i, j)))
            if a == "Corridor":
                if b not in ("LivingRoom", "DiningRoom", "Corridor", "Stairwell", "Kitchen", "Garden"):
                    continue
                if gap > 330 or min(p.area, q.area) < 1.25e6:
                    continue
                contact = p.buffer(gap + 95).intersection(q.boundary)
                if contact.length < 570:
                    continue
                zone = contact.buffer(gap + 70)
                ids = wall.query(zone, predicate="intersects")
                thick = sh.length(sh.intersection(wall.geometries[ids], zone)).sum() / contact.length
                if thick < 0.74 or (gap < 135 and thick < 1.52):
                    edges.add(k)
                continue
            if a in ("Bathroom", "Cloakroom"):
                if b not in ("Bedroom", "Corridor", "Cloakroom", "Bathroom"):
                    continue
            elif b not in ("Corridor", "Garden"):
                continue
            if b == "Garden" and a not in ("ElevatorShaft", "Stairwell"):
                continue
            side = p.buffer(gap + 90).intersection(q.boundary).length
            if side < 420:
                continue
            residue = min(closest(dt, i, j), closest(sw, i, j))
            score = (
                min(2800, side) / 2800
                + 0.85 * (residue < 480)
                + 0.4 * (k in edges)
                - gap / 700
                + 0.12 * min(3, q.area / 3e6)
            )
            options.append((score, k, residue))
        if not options:
            continue
        options.sort(reverse=True)
        top, k, r = options[0]
        if labs[i] in ("ElevatorShaft", "EquipmentRoom", "Stairwell"):
            if labs[i] != "Stairwell":
                for _, other, _ in options[1:]:
                    edges.discard(other)
            if top > 0 and (labs[i] != "EquipmentRoom" or top > 0.37):
                edges.add(k)
        elif (
            not any(i in edge for edge in edges if "Balcony" not in (labs[edge[0]], labs[edge[1]]))
            and top > 0.27
        ):
            edges.add(k)
    return edges
