"""Complete secondary functions after arbitration, preserving the primary label."""
from collections import defaultdict

from .domain import SOURCE_LLM_INFERENCE, SpaceTypePrediction, TextAnnotation
from .classifiers.matching import match_annotations_to_contours
from .classifiers.normalizers import DictionaryTextLabelNormalizer
from .classifiers.prompts import STANDARD_SPACE_TYPES
from .classifiers.full_evidence import FullEvidenceClassifier
from .anchor_normalizer import ModelAnchorNormalizer


def complete_anchors(contours, texts, predictions, normalizer, *, locations=True):
    """Use original text positions; no inferred coordinates or room-level mappings."""
    originals = list(predictions)
    names = list(dict.fromkeys(item.raw_text for item in texts if item.raw_text and item.raw_text.strip()))
    known = DictionaryTextLabelNormalizer().normalize(names)
    missing = [name for name in names if name not in known]
    mapped = normalizer.normalize(missing) if missing else {}
    annotations = [TextAnnotation(item.raw_text, item.point, mapped[item.raw_text]) for item in texts
                   if item.raw_text in missing and mapped.get(item.raw_text) in STANDARD_SPACE_TYPES]
    candidates = defaultdict(list)
    for hit in match_annotations_to_contours(contours, annotations):
        candidates[hit.contour_id].append(hit)
    existing = defaultdict(list)
    for prediction in originals:
        existing[prediction.contour_id].append(prediction)
    for rid, hits in candidates.items():
        types = [label for prediction in existing[rid] for label in prediction.types]
        anchored = {(pred.types[0], tuple(pred.annotation.point)) for pred in existing[rid]
                    if pred.annotation is not None and pred.types}
        supported = anchored | {(hit.types[0], tuple(hit.annotation.point)) for hit in hits}
        conflicting = {point for label, point in supported
                       if any(other != label and xy == point for other, xy in supported)}
        supported = {pair for pair in supported if pair[1] not in conflicting}
        if not types or types[0] not in {label for label, point in supported}:
            continue
        for hit in hits:
            label, point = hit.types[0], tuple(hit.annotation.point)
            if (label, point) in anchored or point in conflicting:
                continue
            if label not in types:
                if not any(other == types[0] and xy != point for other, xy in supported):
                    continue
                if not locations:
                    originals.append(SpaceTypePrediction(rid, [label], source=SOURCE_LLM_INFERENCE))
                types.append(label)
            if locations:
                originals.append(hit)
                anchored.add((label, point))
    return originals


class AnchorCompletedClassifier(FullEvidenceClassifier):
    """Formal v3 classifier: evidence arbitration followed by secondary anchor completion."""

    def __init__(self, *, normalizer=None, **options):
        super().__init__(**options)
        self.normalizer = normalizer if normalizer is not None else ModelAnchorNormalizer(self.client, self.model)

    def classify(self, **inputs):
        predictions = super().classify(**inputs)
        return self.complete(inputs['contours'], inputs['texts'], predictions, self.normalizer)

    complete = staticmethod(complete_anchors)
