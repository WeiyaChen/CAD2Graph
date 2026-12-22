"""Pure output gate: dictionary anchors are immutable; other labels pass through."""
from __future__ import annotations

from ..domain import SpaceTypePrediction


def preserve_dictionary_anchors(initial_predictions, revised_predictions):
    """Return original nonempty anchor predictions, then unanchored revisions.

    Full label order, duplicate anchor records, source and annotation are retained.
    Empty initial records are not anchors. Neither input is modified. The function
    can wrap a live agent's output exactly as it wraps saved model predictions.
    """
    initial = [p for p in initial_predictions if p.types]
    frozen_ids = {p.contour_id for p in initial}
    return initial + [p for p in revised_predictions if p.contour_id not in frozen_ids]
