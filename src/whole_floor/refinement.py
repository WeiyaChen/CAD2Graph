"""Resolve shared spaces, circulation paths and access on the final partition."""

import numpy as np
import shapely as sh
from shapely.geometry import Point, LineString
import cv2
from collections import Counter, defaultdict
from .partition import adjacency_partition, group, normalized, small_components, swings

HALL = "Corridor"
LIVING = "LivingRoom"
DINING = "DiningRoom"
OPEN = {HALL, LIVING, DINING}


def architectural(d, portals):
    # Remove long radial strokes of swinging leaves before sealing openings.
    strokes = [p for k, p, c in d["parts"] if k in ("wall", "rail")]
    ops = [p for k, p, c in d["parts"] if k == "opening" and not c]
    reject = set()
    tree = sh.STRtree([LineString(p) for p in ops])
    for m, e, u, r in portals:
        hinge = m - e * r / 2
        leaf = LineString([hinge, hinge + u * r])
        for j in tree.query(leaf, predicate="dwithin", distance=85):
            line = tree.geometries[j]
            if line.length < 0.32 * r or line.length > 1.58 * r:
                continue
            if line.intersection(leaf.buffer(92)).length > 0.76 * line.length:
                reject.add(int(j))
        strokes.append(np.array([m - e * (r / 2 + 130), m + e * (r / 2 + 130)]))
    strokes.extend(p for i, p in enumerate(ops) if i not in reject)
    return strokes


def parts(g, min_area=3.0e5):
    for p in sh.get_parts(g):
        if p.geom_type == "Polygon" and p.area > min_area and not p.buffer(-160).is_empty:
            yield p


def conflict_free(items):
    # Clip only geometric overlaps, leaving touching edges intact.
    out = []
    pp = []
    for g, t in items:
        if not g.is_valid:
            g = g.buffer(0)
        idx = np.flatnonzero(sh.intersects(pp, g))
        if len(idx) and any(g.intersection(pp[j]).area > 0.01 for j in idx):
            g = g.difference(sh.union_all([pp[j] for j in idx]))
        for q in sh.get_parts(g):
            if q.geom_type == "Polygon" and q.area >= 2.0e5:
                out.append((q, t))
                pp.append(q)
    return out


def coords(g):
    v = g.simplify(115)
    bounds = np.array(g.bounds).reshape(2, 2)
    corners = np.array(v.exterior.coords)

    def axis(i):
        z = corners[:, i]
        dist = abs(np.diff(corners[:, 1 - i]))
        values = sorted(list((z[1:] + z[:-1])[dist > 420] / 2) + list(bounds[:, i]))
        groups = []
        for x in values:
            if not groups or x - groups[-1][0] > 165:
                groups.append([])
            groups[-1].append(x)
        return np.array([np.mean(a) for a in groups])

    return axis(0), axis(1)


def smooth(g):
    h = (
        g.buffer(170, join_style="mitre")
        .buffer(-340, join_style="mitre")
        .buffer(170, join_style="mitre")
    )
    if h.geom_type == "Polygon" and h.area > 0.84 * g.area:
        return h
    return g


def rectangle(g, point, cat, others, axes):
    ranges = []
    a, b = (2500, 5900) if cat == LIVING else (1440, 4890)
    for px, axis in zip(point.coords[0], axes):
        candidates = [
            (x, y)
            for x in axis
            if x < px + 120
            for y in axis
            if y > px - 120 and a * 0.77 < y - x < b * 1.16
        ]
        if not candidates:
            return None
        ranges.append(candidates)
    rects = np.array([(x, y, u, v) for x, u in ranges[0] for y, v in ranges[1]])
    lo = rects[:, :2]
    hi = rects[:, 2:]
    dims = hi - lo
    widths = np.min(dims, 1)
    lengths = np.max(dims, 1)
    score = -np.abs(np.log(lengths / widths / 1.19)) * 0.74
    score -= np.abs(np.log(widths * lengths / (16e6 if cat == LIVING else 8.6e6))) * 0.58
    score -= np.linalg.norm(((hi + lo) / 2 - np.array(point.coords)[0]) / dims, axis=1) * 0.95
    for t, q in others:
        if q.equals(point):
            continue
        inside = ((lo + 90 < q.coords[0]) & (hi - 90 > q.coords[0])).all(1)
        score -= np.where(inside, 2.5 if t == HALL else 6.0, 0.0)
    ix = np.argsort(-score)[:55]
    boxes = sh.box(*rects[ix].T)
    fit = sh.area(sh.intersection(boxes, g)) / sh.area(boxes)
    support = sh.length(sh.intersection(sh.boundary(boxes), g.boundary.buffer(145))) / sh.length(boxes)
    cost = score[ix] - 6 * (1 - fit) + 1.3 * support
    j = np.argmax(cost)
    if fit[j] < 0.72 or cost[j] < -1.75:
        return None
    return boxes[j]


def rooms(g, prior, notes):
    if any(t not in OPEN for t, q in notes):
        return
    if any(t != HALL for p, t in prior) and not notes:
        return
    active = [(k, q) for k, q in notes if k in (LIVING, DINING)]
    if any(not any(k == t for k, q in active) for p, t in prior if t != HALL and p.area > 2.4e6):
        return
    poly = smooth(g)
    if not active:
        if len(prior) >= 2 and g.area < 45e6:
            return [(poly, HALL)]
        return
    if len(active) > 2 or len({t for t, c in active}) < len(active):
        return
    axes = coords(poly)
    result = []
    for t, c in sorted(active, key=lambda a: a[0] != LIVING):
        rect = rectangle(poly, c, t, notes, axes)
        if rect is None:
            return
        h = rect.intersection(poly)
        geom = max(parts(h, 1.6e6), key=lambda x: x.area, default=None)
        if geom is None or geom.distance(c) > 160:
            return
        result.append((geom, t))
        poly = poly.difference(geom)
    for q in parts(poly, 1.1e6):
        if q.buffer(-330).is_empty:
            continue
        result.append((q, HALL))
    return result


def axis_candidates(poly, q, t, notes, axes):
    ranges = []
    nmin, nmax, typical = (2150, 6200, 3900) if t == LIVING else (1350, 5200, 2750)
    for dim, (c, axis) in enumerate(zip(q.coords[0], axes)):
        coords = list(axis)
        for k, p in notes:
            if k == HALL:
                v = p.coords[0][dim]
                for w in [v - 590, v + 590]:
                    if min(abs(axis - w), default=0) > 215 and axis[0] < w < axis[-1]:
                        coords.append(w)
        for val in axis:
            if abs(val - c) > typical * 1.55:
                continue
            for w in [val - 1130, val + 1130]:
                if min([abs(x - w) for x in coords], default=0) > 260 and axis[0] < w < axis[-1]:
                    coords.append(w)
        ranges.append(
            [(x, y) for x in coords if x < c + 75 for y in coords if y > c - 75 and nmin < y - x < nmax]
        )
    if not all(ranges):
        return []
    rects = np.array([(x, y, u, v) for x, u in ranges[0] for y, v in ranges[1]])
    lo = rects[:, :2]
    hi = rects[:, 2:]
    dims = hi - lo
    size = dims[:, 0] * dims[:, 1]
    asp = dims.max(1) / dims.min(1)
    score = -0.54 * abs(np.log(asp / (1.11 if t == LIVING else 1.28))) - 0.45 * abs(
        np.log(size / (15.0e6 if t == LIVING else 7.75e6))
    )
    score -= np.linalg.norm(((hi + lo) / 2 - q.coords[0]) / dims, axis=1) * 0.75
    for kt, pt in notes:
        if pt.equals(q):
            continue
        margin = np.minimum(np.array(pt.coords[0]) - lo, hi - np.array(pt.coords[0])).min(1)
        score -= np.clip((margin + 410) / 650, 0, 1) * (2.2 if kt == HALL else 5)
    for l, axis in enumerate(axes):
        for z in (lo[:, l], hi[:, l]):
            score += np.where(np.min(abs(axis[:, None] - z), 0) < 145, 0.235, 0)
    ix = np.argsort(-score)[:125]
    boxes = sh.box(*rects[ix].T)
    fit = sh.area(sh.intersection(poly, boxes)) / size[ix]
    zone = poly.boundary.buffer(130)
    wt = sh.length(sh.intersection(sh.boundary(boxes), zone)) / sh.length(boxes)
    score = score[ix] - 6.4 * (1 - fit) + 1.3 * wt
    out = []
    for j in np.argsort(-score):
        if score[j] < -1.8 or fit[j] < 0.74:
            continue
        bounds = rects[ix[j]]
        if any(np.max(abs(bounds - a[2])) < 260 for a in out):
            continue
        out.append((boxes[j], score[j], bounds))
        if len(out) >= 14:
            break
    return out


def choose(poly, active, notes, doors):
    axes = coords(poly)
    lists = [axis_candidates(poly, c, t, notes, axes) for t, c in active]
    if not all(lists):
        return
    # Cost of blocking straight access through narrow junctions and doorways.
    lo = np.array(poly.bounds[:2])
    hi = np.array(poly.bounds[2:])
    step = 140.0
    xs, ys = np.meshgrid(np.arange(lo[0] + 60, hi[0], step), np.arange(lo[1] + 60, hi[1], step))
    base = sh.contains_xy(poly, xs, ys)
    if not base.any():
        return
    rr = []
    for group_ in lists:
        vals = []
        for rect, s, r in group_:
            mask = (xs > r[0]) & (xs < r[2]) & (ys > r[1]) & (ys < r[3]) & base
            blocks = sum(rect.contains(c) for c in doors)
            vals.append((rect, s - 0.42 * blocks, r, mask))
        rr.append(vals)
    if len(rr) == 1:
        rr.append([(None, 0, None, np.zeros_like(base))])
    best = None
    rank = -1e6
    for a, s1, u, m1 in rr[0]:
        for b, s2, v, m2 in rr[1]:
            clash = (m1 & m2).sum()
            if clash > 16:
                continue
            used = m1 | m2
            path = (base & ~used).astype("uint8")
            total = path.sum()
            if total < 54:
                continue
            cut = cv2.morphologyEx(
                path,
                cv2.MORPH_OPEN,
                np.ones((5, 5), np.uint8),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            num, cc, props, centers = cv2.connectedComponentsWithStats(cut, connectivity=4)
            if num < 2:
                continue
            largest = props[1:, cv2.CC_STAT_AREA].max()
            thin = cv2.erode(
                cut, np.ones((13, 13), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
            ).sum()
            s = s1 + s2 - 0.025 * clash - 2.6 * (1 - largest / total) - 0.006 * thin
            if b is not None:
                gap = max(np.r_[u[:2] - v[2:], v[:2] - u[2:]])
                if 700 < gap < 1670:
                    s += 0.52 - 0.0006 * abs(gap - 1100)
                elif gap > 0 and gap < 740:
                    s -= 0.55
            if s > rank:
                rank = s
                best = [a, b]
    return best


def joint(g, prior, notes, doorpoints):
    coarse = rooms(g, prior, notes)
    if any(k not in OPEN for k, c in notes):
        return coarse
    active = [(k, c) for k, c in notes if k != HALL]
    if not 1 <= len(active) <= 2 or len(set(t for t, c in active)) < len(active):
        return coarse
    if not any(k == HALL for k, c in notes) and len(active) == 1:
        return coarse
    if any(not any(k == t for k, c in active) for p, t in prior if t != HALL and p.area > 2.4e6):
        return coarse
    poly = smooth(g)
    doors = [p for p in doorpoints if poly.contains(p)]
    boxes = choose(poly, active, notes, doors)
    if not boxes:
        return coarse
    out = []
    for (t, q), box in zip(active, boxes):
        geom = max(parts(poly.intersection(box), 1.55e6), key=lambda x: x.area, default=None)
        if geom is None or geom.distance(q) > 190:
            return coarse
        out.append((geom, t))
        poly = poly.difference(geom)
    for room in parts(poly, 1.3e6):
        if not room.buffer(-365).is_empty:
            out.append((room, HALL))
    if not any(t == HALL for p, t in out):
        return coarse
    return out


def partitioner(portals):
    doors = [Point(m + u * k) for m, e, u, r in portals for k in (-535, 535)]
    return lambda g, prior, notes: joint(g, prior, notes, doors)


def plausible(g, t):
    size = {
        "Corridor": 1.45,
        "LivingRoom": 5.5,
        "DiningRoom": 2.2,
        "Bedroom": 3.1,
        "Kitchen": 1.9,
        "Bathroom": 1.85,
        "ElevatorShaft": 2.3,
        "Stairwell": 3.2,
        "Garden": 0.8,
    }.get(t, 0.3)
    return g.area > size * 1e6


def adjacency_joint(d, ps, types):
    edges = set()
    for i, j in adjacency_partition(d, ps, types):
        a, b = types[i], types[j]
        p, q = ps[i], ps[j]
        if not plausible(p, a) or not plausible(q, b):
            continue
        if a == b and a not in (HALL,):
            continue
        if a == b == HALL and min(p.area, q.area) < 3.1e6:
            continue
        edges.add((i, j))
    return edges


def reinforcement(d, lines, portals):
    out = list(lines)
    for m, e, u, r in portals:
        out.append(np.array([m - e * (r / 2 + 240), m + e * (r / 2 + 240)]))
    for q in d["doors"]:
        if q.is_empty or q.area > 5.0e6:
            continue
        x, y, u, v = q.bounds
        if u - x < 400 and v - y > 480:
            out.append(np.array([[(x + u) * 0.5, y - 135], [(x + u) * 0.5, v + 135]]))
        if v - y < 400 and u - x > 480:
            out.append(np.array([[x - 135, (y + v) * 0.5], [u + 135, (y + v) * 0.5]]))
    return out


def multi(d, portals):
    strokes = architectural(d, portals)
    alt = reinforcement(d, strokes, portals)
    pools = [small_components(strokes, 280, px=30), small_components(alt, 690, px=30, axis=True)]
    for level, z in enumerate(pools):
        for g in z:
            if 1.35e6 < g.area < 105e6 and not g.buffer(-280).is_empty:
                yield level, g


def revise(d, old, portals, component_source=multi):
    labels = [(group(k), q) for k, q in normalized(d)]
    ps = np.array([g for g, t in old], dtype=object)
    tree = sh.STRtree(ps)
    prio = []
    for lev, p in component_source(d, portals):
        js = tree.query(p, predicate="intersects")
        ov = sh.area(sh.intersection(ps[js], p))
        anchors = [(k, c) for k, c in labels if p.contains(c)]
        keep = {int(j) for j, a in zip(js, ov) if old[j][1] in OPEN and a > 0.43 * ps[j].area}
        if not keep:
            continue
        if sum(a for a, j in zip(ov, js) if j in keep) < p.area * 0.27:
            continue
        fixed = [ps[j] for j in js if j not in keep]
        if fixed:
            p = p.difference(sh.union_all(fixed))
        for g in parts(p, 1.25e6):
            notes = [(k, c) for k, c in anchors if g.contains(c) and k in OPEN]
            ks = [k for k, c in notes]
            if ks.count(LIVING) > 1 or ks.count(DINING) > 1:
                continue
            use = {j for j in keep if g.intersection(ps[j]).area > 0.41 * ps[j].area}
            if not use:
                continue
            if HALL not in ks and not any(old[j][1] == HALL for j in use):
                if not (LIVING in ks and DINING in ks and g.area / g.envelope.area < 0.85):
                    continue
            prior = [old[j] for j in sorted(use)]
            if any(k not in ks and k != HALL and s.area > 2.4e6 for s, k in prior):
                continue
            if lev and g.area < 5e6 and HALL not in ks:
                continue
            cost = lev + 0.29 * (ks.count(HALL) > 1) + 0.06 * len(ks)
            prio.append((cost, g, notes, use, prior))
    return sorted(prio, key=lambda it: it[0])


def rebuild_multi(d, old, portals, component_source=multi, partitioner=partitioner):
    solve = partitioner(portals)
    added = []
    gone = set()
    for cost, g, notes, idx, prior in revise(d, old, portals, component_source):
        if gone & idx:
            continue
        out = solve(g, prior, notes)
        if not out or not any(t == HALL for p, t in out):
            continue
        if sum(p.area for p, t in out) < g.area * 0.73:
            continue
        added.extend(out)
        gone.update(idx)
    return conflict_free([v for j, v in enumerate(old) if j not in gone] + added)


def predict_multiscale(d, old):
    return rebuild_multi(d, old, swings(d))


def adjacency_multiscale(d, ps, types):
    pairs = adjacency_joint(d, ps, types)
    if not ps:
        return pairs
    tree = sh.STRtree(ps)

    def redundant(i, j):
        pair = {types[i], types[j]}
        if pair in ({"Corridor", "Corridor"}, {"Corridor", "EquipmentRoom"}):
            h = i if types[i] == HALL else j
            if ps[h].area < 3.6e6:
                return True
        if pair == {"Corridor", "EquipmentRoom"}:
            k = i if types[i] == "EquipmentRoom" else j
            if ps[k].area / ps[k].envelope.area < 0.78 or ps[k].area > 2.5e6:
                return True
        if pair in ({"Corridor", "Bathroom"}, {"Corridor", "Kitchen"}, {"Corridor", "Bedroom"}):
            h = i if types[i] == HALL else j
            if ps[h].area < 2.25e6:
                return True
        return False

    edges = {k for k in pairs if not redundant(*k)}
    # Private sanitary rooms with only a bedroom or dressing room as their access.
    for i, p in enumerate(ps):
        if types[i] not in ("Cloakroom", "Bathroom") or not plausible(p, types[i]):
            continue
        if any(i in e for e in edges):
            continue
        choices = []
        for j in tree.query(p, predicate="dwithin", distance=290):
            if (
                types[j] not in ("Bedroom", "Cloakroom", "Corridor", "Bathroom")
                or i == j
                or types[i] == types[j]
            ):
                continue
            if not plausible(ps[j], types[j]):
                continue
            q = ps[j]
            s = p.buffer(340).intersection(q.boundary).length
            if s > 630:
                choices.append((s - (p.distance(q) * 5), int(j)))
        if choices:
            edges.add(tuple(sorted((i, max(choices)[1]))))
    return edges


def strokes(d):
    return [
        Point(x.mean(0))
        for k, x, _ in d["parts"]
        if k == "stairs" and len(x) == 2 and 725 < np.ptp(x, 0).max() < 2600 and np.ptp(x, 0).min() < 35
    ]


def staircase(g, steps, notes):
    cands = [c for c in steps if g.contains(c)]
    if len(cands) < 6 or g.area < 9e6:
        return
    possible = []
    for axis in (0, 1):
        for v in coords(g)[axis]:
            for sign in (1, -1):
                a = [-1e7, -1e7]
                b = [1e7, 1e7]
                if sign == 1:
                    b[axis] = v
                else:
                    a[axis] = v
                bounds = sh.box(*a, *b)
                pts = sum(bounds.contains(q) for q in cands)
                if pts < 0.86 * len(cands):
                    continue
                area = g.intersection(bounds)
                if area.geom_type != "Polygon" or area.area < 5.4e6:
                    continue
                other = g.difference(bounds)
                if other.geom_type != "Polygon" or other.area < 2.0e6:
                    continue
                if any(area.contains(t) for t in notes):
                    continue
                dims = np.sort(np.diff(np.array(area.bounds).reshape(2, 2), axis=0)[0]) / 1000
                if dims[0] < 1.75 or dims[0] > 3.8 or dims[1] > 8.8:
                    continue
                val = (
                    area.area / area.envelope.area
                    + 0.65 * other.area / other.envelope.area
                    - 0.23 * abs(dims[0] - 2.55)
                )
                if val > 1.15:
                    possible.append((val, [(area, "Stairwell"), (other, HALL)]))
    if possible:
        return max(possible, key=lambda x: x[0])[1]


def refine(d, items):
    ann = normalized(d)
    steps = strokes(d)
    out = []
    for p, t in items:
        if t in (HALL, "Stairwell") and p.area > 8e6:
            notes = [q for k, q in ann if group(k) == HALL and p.contains(q)]
            changed = staircase(p, steps, notes)
            if changed:
                out.extend(changed)
                continue
        if t == HALL and p.area > 6e6:
            pieces = list(parts(p.buffer(-275, join_style="mitre"), 0.5e6))
            if len(pieces) > 1:
                grown = [
                    s
                    for g in pieces
                    for s in parts(g.buffer(277, join_style="mitre").intersection(p), 1.25e6)
                ]
                if sum(g.area for g in grown) > 0.84 * p.area and len(grown) > 1:
                    out.extend((s, HALL) for s in grown)
                    continue
        out.append((p, t))
    return conflict_free(out)


def predict_stairs(d, old):
    return refine(d, predict_multiscale(d, old))


def adjacency_stairs(d, ps, types):
    base = adjacency_multiscale(d, ps, types)
    ann = normalized(d)
    tagged = [any(p.contains(c) and group(k) == t for k, c in ann) for p, t in zip(ps, types)]
    arcs = [Point(m) for m, e, u, r in swings(d)]

    def distances(gs):
        return sh.distance(np.array(ps, dtype=object)[:, None], np.array(gs, dtype=object)[None, :])

    s = distances(arcs)
    v = distances(d["doors"])

    def evidence(i, j):
        return min((s[i] + s[j]).min(initial=1e5), (v[i] + v[j]).min(initial=1e5))

    out = set()
    for i, j in base:
        a, b = types[i], types[j]
        pair = {a, b}
        p, q = ps[i], ps[j]
        res = evidence(i, j)
        weak = res > 450
        if HALL in pair:
            ids = [z for z in (i, j) if types[z] == HALL]
            if any(not tagged[z] and ps[z].area < 5.8e6 for z in ids) and res > 265:
                continue
            if any(ps[z].area < 2.5e6 for z in ids) and weak:
                continue
            if a == b and weak and min(p.area, q.area) < 6.0e6:
                continue
            if "EquipmentRoom" in pair and res > 395:
                continue
            if "Kitchen" in pair and weak and p.distance(q) > 60:
                continue
        if pair == {"Bedroom", "Balcony"} and weak:
            contact = p.buffer(350).intersection(q.boundary).length
            if contact < 1700 or p.distance(q) > 205:
                continue
        if pair in ({"Bedroom", "LivingRoom"}, {"Bedroom", "DiningRoom"}) and weak:
            continue
        if any(
            t in ("Balcony", "Garden") and not tagged[z] and ps[z].area < 1.8e6
            for z, t in ((i, a), (j, b))
        ):
            continue
        out.add((i, j))
    return out


def local_map(lines):
    arrays = [np.rint(a / 55).astype(np.int32) for a in lines]
    bounds = np.array([[*p.min(0), *p.max(0)] for p in arrays])

    def sample(c):
        mid = np.rint(np.array(c.coords[0]) / 55).astype(np.int32)
        lo = mid - 250
        keep = np.flatnonzero((bounds[:, :2] <= mid + 250).all(1) & (bounds[:, 2:] >= lo).all(1))
        if not len(keep):
            return
        canvas = np.zeros((501, 501), np.uint8)
        cv2.polylines(canvas, [arrays[i] - lo for i in keep], False, 255)
        canvas = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return canvas > 0, lo

    return sample


def ribbons(sample, c, public):
    data = sample(c)
    if data is None:
        return
    field, lo = data
    options = []
    for axis, a in enumerate((field, field.T)):
        # a has rows perpendicular to movement, columns parallel to the corridor.
        for center in range(244, 257, 2):
            upper = np.max(np.where(a[:center, :], np.arange(center)[:, None], -1), 0) + 1
            lower = np.min(np.where(a[center:, :], np.arange(center, len(a))[:, None], len(a)), 0)
            for width in [24, 30, 36] if public else [18, 21, 24]:
                y = center - width // 2
                z = y + width
                bad = np.flatnonzero((upper > y + 2) | (lower < z - 2))
                x1 = max(bad[bad <= 250], default=-1) + 1
                x2 = min(bad[bad > 250], default=501)
                if x1 == 0 or x2 == 501 or x2 - x1 < 45 or x1 >= 250:
                    continue
                aa = upper[x1:x2]
                bb = lower[x1:x2]
                coverage = np.mean(
                    (np.abs(aa - y) <= 4).astype(float) + (np.abs(bb - z) <= 4).astype(float)
                )
                weight = (
                    min(160, x2 - x1) * 0.010
                    + coverage * 0.75
                    - 0.024 * abs(width - (27 if public else 21))
                    - 0.035 * abs(250 - center)
                )
                if coverage < 0.35:
                    continue
                xy = np.array([[x1, y], [x2 - 1, z - 1]])
                if axis:
                    xy = xy[:, ::-1]
                room = sh.box(*((xy + lo) * 55.0).ravel())
                options.append((weight, room, axis))
    if options:
        return max(options, key=lambda t: t[0])


def visible(d, ps, step=45):
    # Each horizontal or vertical scanline contributes only for unobstructed spans.
    if not ps:
        return {}
    bounds = sh.total_bounds(ps)
    lo = bounds[:2] - 200
    nx, ny = np.ceil((bounds[2:] - lo + 200) / step).astype(int)
    if nx * ny > 12500000:
        return {}
    labels = np.zeros((ny, nx), np.int32)
    wall = np.zeros_like(labels, np.uint8)

    def pixel(x):
        return np.rint((x - lo) / step).astype(np.int32)

    for i, p in enumerate(ps):
        cv2.fillPoly(labels, [pixel(np.array(r.coords)) for r in (p.exterior, *p.interiors)], i + 1)
    for k, x, _ in d["parts"]:
        if k == "wall":
            cv2.polylines(wall, [pixel(x)], False, 1, 1)
    # Exclude a narrow rim of each room to ignore thin slivers beyond a jamb.
    labels[cv2.erode(labels.astype(np.float32), np.ones((3, 3), np.uint8)) != labels] = 0
    labels[wall > 0] = 0
    counts = defaultdict(lambda: [0, 0, 0])
    for a, b in [(labels, wall), (labels.T, wall.T)]:
        y, x = np.nonzero((a[:, 1:] != a[:, :-1]))
        left = a[y, x]
        right = a[y, x + 1]
        keep = (left > 0) | (right > 0)
        y = y[keep]
        x = x[keep]
        left = left[keep]
        right = right[keep]
        cross = (
            (left[:-1] > 0)
            & (right[1:] > 0)
            & (left[:-1] != right[1:])
            & (y[:-1] == y[1:])
            & (x[1:] - x[:-1] <= 850 / step)
        )
        idx = np.flatnonzero(cross)
        w = np.cumsum(b, axis=1, dtype=np.int32)
        r = y[idx]
        c = x[idx]
        z = x[idx + 1]
        for i, j, span, blocks in zip(
            left[idx] - 1, right[idx + 1] - 1, (z - c) * step, w[r, z] - w[r, c]
        ):
            pair = tuple(sorted((int(i), int(j))))
            s = counts[pair]
            s[0] += step
            if blocks == 0:
                s[1] += step
                if span < 465:
                    s[2] += step
    return counts


def prune_halls(d, ps, ts, base, paths):
    ann = normalized(d)
    tagged = [any(p.contains(c) and group(k) == t for k, c in ann) for p, t in zip(ps, ts)]
    deg = Counter(j for e in base for j in e)
    out = set()
    for i, j in base:
        a, b = ts[i], ts[j]
        pair = {a, b}
        weak = False
        for u, v in ((i, j), (j, i)):
            if ts[u] != HALL:
                continue
            if not tagged[u]:
                if (
                    deg[u] <= 2
                    or ts[v] in ("Stairwell", "Balcony", "EquipmentRoom")
                    or ps[u].area < 2.8e6
                ):
                    weak = True
            if deg[u] <= 2 and ps[u].area < 6.0e6:
                weak = True
            if ts[v] == "Cloakroom" and deg[v] > 1:
                weak = True
        if weak:
            continue
        all_, clear, short = paths.get((i, j), (0, 0, 0))
        if pair == {"Bathroom", "Bedroom"} and all_ > 450 and clear < 270 and max(deg[i], deg[j]) > 1:
            continue
        if "Balcony" in pair and pair & {"Bedroom", DINING} and all_ > 600 and clear < 660:
            continue
        if pair == {"Kitchen", HALL} and all_ > 550 and clear < 370:
            continue
        out.add((i, j))
    return out


def adjacency_visibility(d, ps, ts):
    paths = visible(d, ps)
    base = adjacency_stairs(d, ps, ts)
    out = prune_halls(d, ps, ts, base, paths)
    tree = sh.STRtree(ps)
    for i, p in enumerate(ps):
        if ts[i] != DINING or p.area < 2.7e6:
            continue
        for j in tree.query(p, predicate="dwithin", distance=1460):
            if ts[j] != LIVING or ps[j].area < 6.0e6:
                continue
            gap = p.distance(ps[j])
            touch = p.buffer(gap + 115).intersection(ps[j].boundary).length
            if touch > 1240:
                out.add(tuple(sorted((i, int(j)))))
    for (i, j), (touch, clear, short) in paths.items():
        if (i, j) in base:
            continue
        a, b = ts[i], ts[j]
        pair = {a, b}
        if not all(plausible(ps[z], ts[z]) for z in (i, j)):
            continue
        if pair in (
            {"Cloakroom", "Bedroom"},
            {"Bedroom", "Bathroom"},
            {"Kitchen", DINING},
            {"Bathroom", "Cloakroom"},
        ):
            if clear >= 405 or ("Cloakroom" in pair and touch >= 1020):
                out.add((i, j))
        if pair in ({HALL, "Bedroom"}, {HALL, "Bathroom"}, {HALL, "StudyRoom"}, {HALL, "EquipmentRoom"}):
            h = i if a == HALL else j
            if ps[h].area > 4.5e6 and clear >= 520:
                out.add((i, j))
        if "Balcony" in pair and pair & {LIVING, "Bedroom", "Garden"} and short >= 1260:
            out.add((i, j))
    return out


def stretch(d, items):
    ann = normalized(d)
    anchors = [(k, q) for k, q in ann if group(k) == HALL]
    if not anchors:
        return items
    lines = architectural(d, swings(d))
    if not lines:
        return items
    sample = local_map(lines)
    for key, q in anchors:
        found = [i for i, (g, t) in enumerate(items) if t == HALL and g.distance(q) < 75]
        if not found:
            continue
        i = max(found, key=lambda j: items[j][0].area)
        p = items[i][0]
        public = key == "PublicCorridor"
        if p.area > (18e6 if public else 10.8e6) or (p.area > 7e6 and p.area / p.envelope.area < 0.48):
            continue
        res = ribbons(sample, q, public)
        if not res:
            continue
        score, g, axis = res
        if score < 1.59 or g.intersection(p).area < 1.0e6:
            continue
        if g.difference(p).area < 1.35e6:
            continue
        if any(g.contains(c) and group(k) != HALL for k, c in ann):
            continue
        # Keep rooms behind a wall and all competing room labels.
        fixed = []
        clipped = []
        for j, (room, t) in enumerate(items):
            if j == i:
                continue
            overlap = g.intersection(room).area
            if not overlap or t not in OPEN:
                fixed.append((room, t))
                continue
            if t == HALL:
                if overlap < room.area * 0.29 or any(
                    room.contains(c) and group(k) == HALL for k, c in ann
                ):
                    fixed.append((room, t))
                    continue
                if room.distance(g) < 55 and room.area - overlap < 4.7e6:
                    g = sh.union(g, room)
                    continue
                fixed.append((room, t))
                continue
            if overlap > room.area * 0.47:
                fixed.append((room, t))
                continue
            clipped.append((room, t))
        h = g.union(p)
        touched = [x for x, k in fixed if h.intersects(x)]
        if touched:
            h = h.difference(sh.union_all(touched))
        h = max(parts(h), key=lambda a: p.intersection(a).area, default=None)
        if h is None or h.area - p.area < 1.0e6:
            continue
        if h.intersection(p).area < 0.97 * p.area:
            continue
        if any(x.difference(h).geom_type != "Polygon" for x, k in clipped):
            continue
        items = conflict_free(fixed + [(h, HALL)] + [(x.difference(h), k) for x, k in clipped])
    return items


def restore(d, items):
    ann = normalized(d)
    for _ in range(4):
        ps = [g for g, t in items]
        ts = [t for g, t in items]
        paths = visible(d, ps)
        tags = [set(k for k, c in ann if group(k) == HALL and p.contains(c)) for p in ps]
        possible = []
        for (i, j), (side, clear, short) in paths.items():
            if ts[i] != HALL or ts[j] != HALL or (tags[i] and tags[j]):
                continue
            p, q = ps[i], ps[j]
            size = p.area + q.area
            if clear < 640 or clear < 0.53 * side or short < 470 or p.distance(q) > 150:
                continue
            if size > (28e6 if "PublicCorridor" in tags[i] | tags[j] else 15e6):
                continue
            if min(p.area, q.area) < 0.32e6:
                continue
            possible.append((clear, i, j))
        if not possible:
            break
        used = set()
        new = []
        for clear, i, j in sorted(possible, reverse=True):
            if i in used or j in used:
                continue
            joint = ps[i].union(ps[j])
            if joint.geom_type != "Polygon":
                joint = joint.buffer(105, join_style=2).buffer(-105, join_style=2)
            if joint.geom_type != "Polygon":
                continue
            new.append((joint, HALL))
            used.update([i, j])
        if not new:
            break
        items = conflict_free([r for i, r in enumerate(items) if i not in used] + new)
    return items


def predict_corridors(d, old):
    return restore(d, stretch(d, predict_stairs(d, old)))


def door_hits(d, ps):
    boxes = {}
    swung = set()
    if not ps:
        return boxes, swung
    points = []
    for m, e, u, r in swings(d):
        points.append((m, u, r, True))
    for g in d["doors"]:
        if g.area > 3.0e6:
            continue
        dims = np.diff(np.array(g.bounds).reshape(2, 2), axis=0)[0]
        for axis in range(2):
            if dims[axis] > 1.6 * dims[1 - axis]:
                continue
            points.append(
                (np.array(g.centroid.coords[0]), np.eye(2)[axis], max(620, dims[1 - axis]), False)
            )
    tree = sh.STRtree(ps)
    for m, v, r, s in points:
        hits = []
        for sign in (-1, 1):
            line = LineString([m + sign * v * 50, m + sign * v * 1010])
            band = line.buffer(min(380, r * 0.25), cap_style="flat")
            score = [
                (ps[j].intersection(band).area / band.area - 0.00045 * ps[j].distance(Point(m)), int(j))
                for j in tree.query(band, predicate="intersects")
            ]
            if not score:
                break
            hits.append(max(score))
        if len(hits) != 2:
            continue
        (x, i), (y, j) = hits
        if i == j or min(x, y) < 0.11 or x + y < 0.76:
            continue
        e = tuple(sorted((i, j)))
        boxes[e] = max(boxes.get(e, 0), x + y)
        if s:
            swung.add(e)
    return boxes, swung


def adjacency_doors(d, ps, ts):
    prev = adjacency_visibility(d, ps, ts)
    doors, swung = door_hits(d, ps)
    ann = normalized(d)
    tags = [any(group(k) == t and p.contains(q) for k, q in ann) for p, t in zip(ps, ts)]
    deg = Counter(i for e in prev for i in e)
    neigh = [set() for _ in ps]
    for i, j in prev:
        neigh[i].add(j)
        neigh[j].add(i)

    def weak(i):
        if ts[i] != HALL:
            return False
        p = ps[i]
        shape = p.area / p.envelope.area
        if not tags[i] and (deg[i] <= 3 or p.area > 14.0e6 or shape > 0.88):
            return True
        if deg[i] <= 2 and p.area < 9.5e6:
            return True
        if deg[i] <= 4 and shape > 0.91 and p.area < 5.0e6:
            return True
        return False

    out = set()
    for i, j in prev:
        pair = {ts[i], ts[j]}
        if weak(i) or weak(j):
            continue
        door = (i, j) in doors
        if not door:
            if pair == {"Kitchen", "Balcony"} and any(ts[k] == DINING for k in neigh[i] | neigh[j]):
                continue
            if pair == {"Garden", "Balcony"} and ps[i].distance(ps[j]) > 40:
                continue
            if pair == {DINING, LIVING}:
                if ps[i].distance(ps[j]) > 1300:
                    continue
                if ps[i].distance(ps[j]) > 900 and not (neigh[i] & neigh[j]):
                    continue
            if pair in ({"Bedroom", LIVING}, {"Bedroom", DINING}, {"EquipmentRoom", "Bedroom"}):
                continue
        out.add((i, j))
    for (i, j), s in doors.items():
        pair = {ts[i], ts[j]}
        if not all(plausible(ps[k], ts[k]) for k in (i, j)):
            continue
        if pair in (
            {"Bathroom", "Bedroom"},
            {"Bedroom", "Cloakroom"},
            {"Bathroom", "Cloakroom"},
            {"Bedroom", LIVING},
            {"Bedroom", DINING},
        ):
            if (i, j) in swung or s > 1.08:
                out.add((i, j))
        if HALL in pair and not weak(i) and not weak(j) and (i, j) in swung:
            out.add((i, j))
    # Restore access to a private bathroom where the largest shared face belongs to a bedroom.
    for i, p in enumerate(ps):
        if ts[i] != "Bathroom" or any(i in e for e in out):
            continue
        opts = []
        for j, q in enumerate(ps):
            if ts[j] != "Bedroom" or not tags[j] or not tags[i] or p.distance(q) > 315:
                continue
            face = p.buffer(360).intersection(q.boundary).length
            if face < 1350:
                continue
            e = tuple(sorted((i, j)))
            opts.append((face - 4 * p.distance(q) + 1800 * doors.get(e, 0.0), e))
        if opts and max(opts)[0] > 1150:
            out.add(max(opts)[1])
    return out


def adjacency_access(d, ps, ts):
    edges = adjacency_doors(d, ps, ts)
    doors, swung = door_hits(d, ps)
    near = [set() for p in ps]
    for i, j in edges:
        near[i].add(j)
        near[j].add(i)
    ann = normalized(d)
    tags = [any(group(k) == t and p.contains(q) for k, q in ann) for p, t in zip(ps, ts)]
    private = {"Bedroom", "Cloakroom", "Bathroom"}
    lifts = {"ElevatorShaft", "Stairwell", "EquipmentRoom"}
    options = {
        "Bathroom": {"Bedroom", HALL, "Cloakroom"},
        "EquipmentRoom": {HALL, "Garden"},
        "Cloakroom": {"Bathroom", "Bedroom"},
        "ElevatorShaft": {HALL, "Garden", "Stairwell"},
        "Garden": {LIVING, DINING, HALL, "Stairwell", "ElevatorShaft"},
    }

    def confirmed(i, j):
        return tuple(sorted((i, j))) in doors

    def strength(i, j):
        e = tuple(sorted((i, j)))
        g, h = ps[i], ps[j]
        contact = g.buffer(355).intersection(h.boundary).length
        return (
            1.5 * (e in swung)
            + doors.get(e, 0)
            + 0.60 * tags[j]
            + 0.00028 * min(2300, contact)
            - 0.0013 * g.distance(h)
            + 0.12 * min(6, len(near[j]))
            + 0.65 * (ts[j] in options.get(ts[i], {}))
        )

    def reasonable(i, j):
        t, b = ts[i], ts[j]
        p = ps[i]
        a = p.area * 1.0e-6
        if t in options and b not in options[t]:
            if t == "Cloakroom" and b == HALL and any(ts[k] in private for k in near[i]):
                return False
            if t in lifts and b in private | {"Kitchen", LIVING, DINING}:
                return False
            if t == "Bathroom" and b not in private | {HALL}:
                return False
            if not confirmed(i, j):
                return False
        if t in ("Bathroom", "EquipmentRoom", "ElevatorShaft", "Bedroom", "Kitchen"):
            rivals = [
                k
                for k in near[i]
                if k != j
                and (
                    t in ("Bathroom", "EquipmentRoom", "ElevatorShaft") or (b == HALL and ts[k] == HALL)
                )
            ]
            if rivals and any(strength(i, k) > strength(i, j) + 0.26 for k in rivals):
                return False
        if t == "ElevatorShaft" and a < 2.95 and b == HALL and not confirmed(i, j):
            return False
        if t == HALL and b in lifts and len(near[i]) > 4 and not tags[i] and not confirmed(i, j):
            return False
        if t == LIVING and a < 8.5 and not confirmed(i, j):
            return False
        if t == "Garden" and a < 2.95 and not confirmed(i, j):
            return False
        if t == "Kitchen" and a < 2.95 and not confirmed(i, j):
            return False
        if t == HALL and len(near[i]) < 4 and not confirmed(i, j) and p.area / p.envelope.area > 0.65:
            return False
        return True

    out = {(i, j) for i, j in edges if reasonable(i, j) and reasonable(j, i)}
    for i, p in enumerate(ps):
        if (
            ts[i] != "Kitchen"
            or not tags[i]
            or any(i in e and DINING in (ts[e[0]], ts[e[1]]) for e in out)
        ):
            continue
        for j, q in enumerate(ps):
            if ts[j] != DINING or q.area < 4.0e6 or p.distance(q) > 365:
                continue
            if p.buffer(470).intersection(q.boundary).length > 1770:
                out.add(tuple(sorted([i, j])))
    return out
