"""VLM-only space-type baseline for Task 2."""

from __future__ import annotations

import os
from typing import Mapping, Sequence

from ..contracts import ISpaceTypeClassifier
from ..domain import SOURCE_LLM_INFERENCE, SpatialComponent, SpatialContour, SpaceTypePrediction, TextAnnotation
from ..registry import SPACE_TYPE_CLASSIFIERS
from src.vlm.gateway import VLMJsonGateway
from src.vlm.media import prepare_images
from src.vlm.render import contour_overlay_data_url

DEFAULT_TYPES = (
    "Balcony", "Bathroom", "Bedroom", "Cloakroom", "Corridor", "DiningRoom",
    "ElectricalRoom", "ElevatorShaft", "Entrance", "Garden", "Kitchen",
    "LivingRoom", "Stairwell", "StorageRoom", "StudyRoom", "WaterRoom",
)

SYSTEM_PROMPT = (
    "You are a benchmark model for architectural room-type recognition. "
    "Return JSON only and preserve every supplied contour ID exactly."
)

PROMPT_TEMPLATE = (
    "The last image overlays the fixed candidate spaces with their contour IDs. "
    "Classify every ID using exactly one of these labels: %s. "
    "Use the source drawing, visible text, room shape and adjacency. "
    "Return {\"predictions\":[{\"contour_id\":\"inst:Space_001\","
    "\"type\":\"Bedroom\",\"confidence\":0.0}]} only."
)


@SPACE_TYPE_CLASSIFIERS.register("VLMClassifier", aliases=("VLM_CLASSIFIER", "VISION_CLASSIFIER"))
class VLMClassifier(ISpaceTypeClassifier):
    """Classify fixed upstream contours from the source drawing and an ID overlay."""

    name = "VLMClassifier"

    def __init__(self, *, llm_client=None, llm_model: str | None = None,
                 match_tolerance_mm: float = 0.0, min_confidence: float = 0.0,
                 allowed_types: Sequence[str] | None = None, max_side: int = 1600,
                 gateway=None):
        self.match_tolerance_mm = float(match_tolerance_mm or 0.0)
        self.min_confidence = float(min_confidence or 0.0)
        self.allowed_types = tuple(allowed_types or DEFAULT_TYPES)
        self.max_side = int(max_side)
        self.gateway = gateway or VLMJsonGateway(
            llm_client, os.environ.get("CAD2GRAPH_VLM_MODEL") or llm_model)

    def classify(
        self, *, contours: Sequence[SpatialContour] = (), texts: Sequence[TextAnnotation] = (),
        components: Sequence[SpatialComponent] = (),
        adjacency: Mapping[str, Sequence[str]] | None = None,
        context: Mapping | None = None,
    ) -> list[SpaceTypePrediction]:
        contours = list(contours)
        if not contours:
            return []
        images: list[str] = []
        source_path = str((context or {}).get("source_path") or "")
        if source_path:
            try:
                images.extend(prepare_images(source_path, max_pages=1, max_side=self.max_side))
            except Exception as exc:  # overlay remains a valid controlled stage baseline
                print("[VLMClassifier] source image unavailable: %s" % exc)
        images.append(contour_overlay_data_url(contours, texts))
        prompt = PROMPT_TEMPLATE % ", ".join(self.allowed_types)
        payload = self.gateway.ask_json(prompt, images, system_prompt=SYSTEM_PROMPT,
                                        fallback={"predictions": []})
        known = {contour.id for contour in contours}
        predictions: list[SpaceTypePrediction] = []
        seen: set[str] = set()
        rows = payload.get("predictions") if isinstance(payload, dict) else []
        for item in rows if isinstance(rows, list) else []:
            if not isinstance(item, dict):
                continue
            contour_id = str(item.get("contour_id") or "")
            if contour_id not in known and ("inst:" + contour_id) in known:
                contour_id = "inst:" + contour_id
            if contour_id not in known or contour_id in seen:
                continue
            label = str(item.get("type") or "")
            if label not in self.allowed_types:
                continue
            try:
                confidence = float(item.get("confidence", 1.0))
            except (TypeError, ValueError):
                confidence = 1.0
            if confidence < self.min_confidence:
                continue
            seen.add(contour_id)
            predictions.append(SpaceTypePrediction(
                contour_id=contour_id, types=[label], source=SOURCE_LLM_INFERENCE,
                confidence=confidence,
            ))
        return predictions
