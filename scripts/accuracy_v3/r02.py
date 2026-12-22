"""Close openings on straight layer linework at ~1 m. Add uncovered prior proposals, subdivide by native text."""
from geometry import *
def predict(d):
    raw=components(material(d,'straight'))
    return label_all(fuse(raw,d['pre']),d)
