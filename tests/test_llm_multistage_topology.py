import unittest

from src.spatial.classifiers.llm_multistage import LLMMultiStageClassifier
from src.spatial.domain import (
    SOURCE_TEXT_MATCH,
    SpaceTypePrediction,
    SpatialComponent,
    SpatialContour,
    TextAnnotation,
)


class FakeNormalizer:
    def normalize(self, texts):
        return {text: "Bedroom" for text in texts}


class CapturingGateway:
    def __init__(self, payload):
        self.payload = payload
        self.prompts = []

    def ask_json(self, prompt, _fallback):
        self.prompts.append(prompt)
        return self.payload


def contour(identifier, *, neighbors=(), x=0):
    return SpatialContour(
        identifier,
        [(x, 0), (x + 10, 0), (x + 10, 10), (x, 10), (x, 0)],
        area_sqm=12.5,
        neighbors=list(neighbors),
    )


class LLMMultiStageTopologyTests(unittest.TestCase):
    def setUp(self):
        self.target = contour("inst:Space_002", neighbors=["inst:Space_001"])
        self.predictions = [
            SpaceTypePrediction(
                "inst:Space_001", ["Bedroom", "Bedroom"], source=SOURCE_TEXT_MATCH
            ),
            SpaceTypePrediction(
                "inst:Space_001", ["StudyRoom"], source=SOURCE_TEXT_MATCH
            ),
        ]

    def test_weak_mode_preserves_neighbor_id_list(self):
        classifier = LLMMultiStageClassifier(topology_context_mode="weak")
        context = classifier._build_inference_context(
            [self.target], [], None, self.predictions
        )
        self.assertEqual(context["inst:Space_002"]["neighbors"], ["inst:Space_001"])

    def test_enriched_mode_adds_known_types_and_door_connection(self):
        door = SpatialComponent(
            "inst:Door_001",
            category="Door",
            properties={"node": {"bot:interfaceOf": [
                {"@id": "inst:Space_001"}, {"@id": "inst:Space_002"}
            ]}},
        )
        classifier = LLMMultiStageClassifier(topology_context_mode="enriched")
        context = classifier._build_inference_context(
            [self.target], [door], None, self.predictions
        )
        self.assertEqual(context["inst:Space_002"]["neighbors"], [{
            "id": "inst:Space_001",
            "known_types": ["Bedroom", "StudyRoom"],
            "connected_by_door": True,
        }])

    def test_unknown_neighbor_and_malformed_door_are_safe(self):
        malformed = SpatialComponent(
            "inst:Door_bad", category="Door",
            properties={"node": {"bot:interfaceOf": {"unexpected": "shape"}}},
        )
        classifier = LLMMultiStageClassifier(topology_context_mode="enriched")
        context = classifier._build_inference_context(
            [self.target], [malformed], None, []
        )
        self.assertEqual(context["inst:Space_002"]["neighbors"], [{
            "id": "inst:Space_001", "known_types": [], "connected_by_door": False,
        }])

    def test_explicit_adjacency_precedes_contour_neighbors(self):
        classifier = LLMMultiStageClassifier(topology_context_mode="enriched")
        context = classifier._build_inference_context(
            [self.target], [], {"inst:Space_002": ["inst:Space_003"]}, []
        )
        self.assertEqual(
            [item["id"] for item in context["inst:Space_002"]["neighbors"]],
            ["inst:Space_003"],
        )

    def test_invalid_mode_fails_fast(self):
        with self.assertRaises(ValueError):
            LLMMultiStageClassifier(topology_context_mode="semantic-ish")

    def test_stage_two_label_is_context_not_duplicate_inference(self):
        known = contour("inst:Space_001", neighbors=["inst:Space_002"], x=0)
        unknown = contour("inst:Space_002", neighbors=["inst:Space_001"], x=20)
        gateway = CapturingGateway({"inst:Space_002": ["Corridor"]})
        classifier = LLMMultiStageClassifier(
            topology_context_mode="enriched",
            text_normalizer=FakeNormalizer(),
            gateway=gateway,
        )
        predictions = classifier.classify(
            contours=[known, unknown], texts=[TextAnnotation("卧室", (5, 5))]
        )
        self.assertEqual(
            [(item.contour_id, item.types) for item in predictions],
            [("inst:Space_001", ["Bedroom"]), ("inst:Space_002", ["Corridor"])],
        )
        self.assertIn('"known_types": [', gateway.prompts[0])
        self.assertIn('"Bedroom"', gateway.prompts[0])
        self.assertNotIn('"inst:Space_001": {', gateway.prompts[0])


if __name__ == "__main__":
    unittest.main()
