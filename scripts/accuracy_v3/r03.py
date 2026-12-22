"""Preserve narrow rooms with separate horizontal/vertical closure and align secondary contours to the remaining geometry."""
from geometry import *
def predict(d):
    raw=components(material(d,'straight'),1120,axis=True)
    raw=fuse(raw,components(material(d),360),.28)
    return label_all(fuse(raw,d['pre'],.35),d)
