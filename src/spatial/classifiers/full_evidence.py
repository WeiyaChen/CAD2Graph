"""Selected evidence classifier with text-anchor preservation for paired CSS."""
from .disagreement_evidence import DisagreementEvidenceClassifier
from .text_matching import TextMatchingClassifier
from .evidence_agent_v2 import EvidenceReviewAgentV2
from .committee_agent import CommitteeEvidenceAgent
from ..domain import SpaceTypePrediction, SOURCE_LLM_INFERENCE


class FullEvidenceClassifier(DisagreementEvidenceClassifier):
    supports_composite_split = True

    def __init__(self, *, client, model, sagee_classifier):
        if model not in ('DeepSeek-V4-Flash-0731','Qwen3.7-Plus'):
            raise ValueError('Unregistered full-experiment model')
        self.client,self.model,self.sagee=client,model,sagee_classifier
        self.text=TextMatchingClassifier()
        self.context_agent=EvidenceReviewAgentV2(client=client,model=model)
        self.committee=CommitteeEvidenceAgent(client=client,model=model)

    def classify(self, **inputs):
        output=super().classify(**inputs)
        text=self.text.classify(**inputs)
        result=[]
        for prediction in output:
            for label in prediction.types:
                anchors=[p for p in text if p.contour_id==prediction.contour_id and label in p.types]
                if anchors:
                    result.extend(anchors)
                else:
                    result.append(SpaceTypePrediction(prediction.contour_id,[label],source=SOURCE_LLM_INFERENCE))
        return result
