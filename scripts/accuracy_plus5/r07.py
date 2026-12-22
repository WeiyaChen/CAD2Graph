"""Prune opening artifacts, propagate room context and connect across inferred swinging doors and open zones."""
from openings import *
def predict(d):
    return label_all(prune(complete(d,recover(d)),d),d,cls=Context,notes=normalized)
adjacency=links
