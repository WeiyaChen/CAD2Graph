"""Frozen CDT + DS-Flash CSS and layer rescue, assigning added regions by contained normalized text."""
from inputs import *
def predict(d):
    added=d['post'][len(d['old']):]
    rooms=[(g,t[0] if t else '') for g,t in d['old']]
    assert [p for p,_ in rooms]==d['post'][:len(rooms)]
    for p in added:
        tags=[v for v,pt,_ in d['notes'] if v!='Unknown' and p.contains(Point(pt))]
        rooms.append((p,tags[0] if tags else ''))
    return d['pre'],rooms
