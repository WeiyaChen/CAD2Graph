"""VLM-only space-contour baseline for Task 1."""

from __future__ import annotations

import os
from typing import Any, Mapping, Sequence

from ..contracts import ISpatialContourExtractor
from ..domain import SpatialComponent, SpatialContour
from ..registry import CONTOUR_EXTRACTORS
from src.vlm.gateway import VLMJsonGateway
from src.vlm.media import frame_for_path, prepare_images
from src.vlm.schema import valid_normalized_polygon

SYSTEM_PROMPT = (
    "You are an architectural floor-plan segmentation system. Use only visible evidence. "
    "Return one valid JSON object with no Markdown, commentary, categories, or hidden reasoning."
)

PROMPT = """Segment every distinct enclosed or functionally bounded architectural space.
Follow the inside face of walls and ignore dimensions, leaders, furniture, hatches, symbols,
and decorative linework. Include unlabeled rooms and circulation spaces, but do not merge
adjacent rooms and do not infer categories.

Coordinates must be normalized to [0,1], with (0,0) at the TOP-LEFT. Use the fewest vertices
that preserve each space shape (normally 4-16), repeat the first point to close the polygon,
and avoid self-intersections.

Return exactly {"spaces":[{"polygon":[[x,y],...]}]}. If no space is visible, return
{"spaces":[]}. Do not include any other fields or explanation.
"""


@CONTOUR_EXTRACTORS.register("VLMContour", aliases=("VLM_CONTOUR", "VISION_CONTOUR"))
class VLMContourExtractor(ISpatialContourExtractor):
    """Ask a multimodal LLM to return normalized room polygons from the source drawing."""

    name = "VLMContour"
    visualization_suffix = "vlm_contour"

    def __init__(self, *, llm_client=None, llm_model: str | None = None,
                 max_pages: int = 1, max_side: int = 1600, gateway=None, **_shared_params):
        self.max_pages = int(max_pages)
        self.max_side = int(max_side)
        self.gateway = gateway or VLMJsonGateway(
            llm_client, os.environ.get("CAD2GRAPH_VLM_MODEL") or llm_model)
        self._walls: list[Any] = []
        self._points: list[tuple[float, float]] = []

    def extract(
        self, *, walls: Sequence[Any] = (), doors: Sequence[Any] = (),
        windows: Sequence[Any] = (), texts: Sequence[Any] = (),
        components: Sequence[SpatialComponent] = (),
        context: Mapping[str, Any] | None = None,
    ) -> list[SpatialContour]:
        self._walls = list(walls)
        self._points = [tuple(point) for wall in walls for point in getattr(wall, "coords", ())]
        source_path = str((context or {}).get("source_path") or "")
        if not source_path:
            raise RuntimeError("VLMContour requires context['source_path']")
        images = prepare_images(source_path, max_pages=self.max_pages, max_side=self.max_side)
        payload = self.gateway.ask_json(PROMPT, images, system_prompt=SYSTEM_PROMPT,
                                        fallback={"spaces": []})
        frame = frame_for_path(source_path)
        raw_spaces = payload.get("spaces") if isinstance(payload, dict) else []
        results: list[SpatialContour] = []
        for item in raw_spaces if isinstance(raw_spaces, list) else []:
            raw = item.get("polygon") if isinstance(item, dict) else None
            normalized = valid_normalized_polygon(raw)
            if not normalized:
                continue
            coords = [frame.normalized_to_world(point) for point in normalized]
            results.append(SpatialContour(
                id="Space_%03d" % (len(results) + 1), label="Unknown", geometry=coords,
                attributes={"source": "vlm", "coordinate_frame": frame.kind},
            ))
        return results

    def get_visualization_data(self):
        return self._walls, [], None, self._points
