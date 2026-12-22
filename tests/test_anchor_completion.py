from unittest.mock import Mock, patch

from src.spatial.anchor_completion import AnchorCompletedClassifier, complete_anchors
from src.spatial.classifiers.full_evidence import FullEvidenceClassifier
from src.spatial.domain import SOURCE_LLM_INFERENCE, SpatialContour, SpaceTypePrediction, TextAnnotation


ROOM = SpatialContour('r', [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)])
KNOWN = TextAnnotation('更衣', (2, 2), 'Cloakroom')
INITIAL = SpaceTypePrediction('r', ['Cloakroom'], annotation=KNOWN)


def test_adapter_adds_second_function_only_after_review_with_real_point():
    normalizer = Mock()
    normalizer.normalize.return_value = {'主卧室': 'Bedroom', '更衣': 'Kitchen', '28㎡': 'Invalid'}
    classifier = AnchorCompletedClassifier(client=object(), model='DeepSeek-V4-Flash-0731',
                                           sagee_classifier=object(), normalizer=normalizer)
    texts = [KNOWN, TextAnnotation('主卧室', (8, 8)), TextAnnotation('主卧室', (8, 8)), TextAnnotation('28㎡', (7, 7))]
    with patch.object(FullEvidenceClassifier, 'classify', return_value=[INITIAL]) as upstream:
        result = classifier.classify(contours=[ROOM], texts=texts)
    upstream.assert_called_once()
    normalizer.normalize.assert_called_once_with(['主卧室', '28㎡'])
    assert result[0] is INITIAL and len(result) == 2
    assert result[1].types == ['Bedroom'] and result[1].annotation.point == (8, 8)
    assert complete_anchors([ROOM], texts, result, normalizer) == result
    control = complete_anchors([ROOM], texts, [INITIAL], normalizer, locations=False)
    assert [row.types for row in result] == [row.types for row in control]
    assert control[1].annotation is None and control[1].source == SOURCE_LLM_INFERENCE


def test_rejects_overlap_boundary_outside_and_unsupported_primary():
    normalizer = Mock()
    normalizer.normalize.return_value = {'主卧室': 'Bedroom'}
    texts = [KNOWN] + [TextAnnotation('主卧室', point) for point in [(2, 2), (0, 5), (11, 5)]]
    assert complete_anchors([ROOM], texts, [INITIAL], normalizer) == [INITIAL]
    inferred = SpaceTypePrediction('r', ['Kitchen'], source=SOURCE_LLM_INFERENCE)
    assert complete_anchors([ROOM], [TextAnnotation('主卧室', (8, 8))], [inferred], normalizer) == [inferred]


def test_no_normalization_call_for_known_names():
    normalizer = Mock()
    assert complete_anchors([ROOM], [KNOWN], [INITIAL], normalizer) == [INITIAL]
    normalizer.normalize.assert_not_called()
