from unittest.mock import patch
from src.spatial.classifiers.full_evidence import FullEvidenceClassifier
from src.spatial.classifiers.disagreement_evidence import DisagreementEvidenceClassifier
from src.spatial.domain import SpaceTypePrediction,TextAnnotation


def test_css_anchor_adapter_preserves_label_order_and_original_points():
    classifier=FullEvidenceClassifier(client=object(),model='Qwen3.7-Plus',sagee_classifier=object())
    anchors=[SpaceTypePrediction('r',['LivingRoom'],annotation=TextAnnotation('客厅',(1,2),'LivingRoom')),
             SpaceTypePrediction('r',['DiningRoom'],annotation=TextAnnotation('餐厅',(3,4),'DiningRoom'))]
    with patch.object(DisagreementEvidenceClassifier,'classify',return_value=[SpaceTypePrediction('r',['LivingRoom','DiningRoom'])]),patch.object(classifier.text,'classify',return_value=anchors):
        result=classifier.classify(contours=[])
    assert [p.types[0] for p in result]==['LivingRoom','DiningRoom']
    assert [p.annotation.point for p in result]==[(1,2),(3,4)]
    assert classifier.supports_composite_split


def test_changed_label_does_not_inherit_incompatible_text_anchor():
    classifier=FullEvidenceClassifier(client=object(),model='DeepSeek-V4-Flash-0731',sagee_classifier=object())
    with patch.object(DisagreementEvidenceClassifier,'classify',return_value=[SpaceTypePrediction('r',['Kitchen'])]),patch.object(classifier.text,'classify',return_value=[SpaceTypePrediction('r',['Bedroom'],annotation=TextAnnotation('卧室',(1,2),'Bedroom'))]):
        result=classifier.classify(contours=[])
    assert result[0].types==['Kitchen'] and result[0].annotation is None
