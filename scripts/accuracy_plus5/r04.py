"""Short, isotropic seal first. Complete with directional contours, layer proposals and native lobby / shaft terms."""
from extra import *
def boundaries(d):
    straight=material(d,'straight')
    primary=components(straight,420)
    merged=fuse(primary,components(straight,1120,axis=True),.32)
    merged=fuse(merged,components(material(d),300),.28)
    return fuse(merged,d['pre'],.35)
def predict(d):
    return label_all(boundaries(d),d,notes=normalized)
