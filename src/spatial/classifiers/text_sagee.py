"""Dictionary text matching first, with SAGE-E fallback on the full room graph."""
from __future__ import annotations

from collections.abc import Sequence

from ..contracts import ISpaceTypeClassifier
from ..domain import SpaceTypePrediction
from ..registry import SPACE_TYPE_CLASSIFIERS
from .sagee import SageeClassifier
from .text_matching import TextMatchingClassifier


def text_first_predictions(
    text_predictions: Sequence[SpaceTypePrediction],
    sagee_predictions: Sequence[SpaceTypePrediction],
) -> list[SpaceTypePrediction]:
    """Preserve every text hit; use SAGE-E only for contours without text hits.

    No GT labels, confidence tuning or evaluation vocabulary enter this decision.
    Multiple text labels retain their original order, as in TextMatching.
    """
    text = [prediction for prediction in text_predictions if prediction.types]
    matched = {prediction.contour_id for prediction in text}
    return text + [prediction for prediction in sagee_predictions
                   if prediction.contour_id not in matched]


@SPACE_TYPE_CLASSIFIERS.register('TextSAGEE')
class TextSageeClassifier(ISpaceTypeClassifier):
    """TextMatching followed by SAGE-E for spaces without dictionary text hits."""

    name = 'TextSAGEE'
    supports_composite_split = False

    def __init__(self, *, match_tolerance_mm=0.0, min_confidence=0.5,
                 text_normalizer=None, text_normalizer_algorithm='Dictionary',
                 text_normalizer_params=None, weights=None, labels=None, norm=None,
                 sagee_min_confidence=0.0):
        self.text = TextMatchingClassifier(
            match_tolerance_mm=match_tolerance_mm, min_confidence=min_confidence,
            text_normalizer=text_normalizer,
            text_normalizer_algorithm=text_normalizer_algorithm,
            text_normalizer_params=text_normalizer_params,
        )
        self.sagee = SageeClassifier(weights=weights, labels=labels, norm=norm,
                                    min_confidence=sagee_min_confidence)

    def classify(self, *, contours=(), texts=(), components=(), adjacency=None,
                 context=None):
        inputs = dict(contours=contours, texts=texts, components=components,
                      adjacency=adjacency, context=context)
        text = self.text.classify(**inputs)
        # Keep text-labelled nodes in the GNN graph: removing them changes its
        # features and message-passing neighbourhoods, hence the baseline.
        sagee = self.sagee.classify(**inputs)
        return text_first_predictions(text, sagee)
