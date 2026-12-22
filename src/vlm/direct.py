"""End-to-end VLM baseline: drawing image/PDF/SVG -> canonical JSON-LD."""

from __future__ import annotations

from pathlib import Path

from .gateway import VLMJsonGateway
from .media import frame_for_path, prepare_images
from .schema import payload_to_jsonld

SYSTEM_PROMPT = (
    "You are an architectural floor-plan reconstruction system. "
    "Use only evidence visible in the supplied drawing. Return one valid JSON object, "
    "with no Markdown, commentary, or hidden reasoning."
)

PROMPT = """Reconstruct the spatial graph shown in this floor plan.

Identify every distinct enclosed or functionally bounded architectural space. Follow the
inside face of walls when estimating its polygon; ignore dimensions, leaders, furniture,
hatches, and decorative linework. Do not merge adjacent rooms. Coordinates must be
normalized image coordinates in [0,1], with (0,0) at the TOP-LEFT. Use the fewest vertices
that preserve the room shape (normally 4-16), and close each polygon by repeating its first
point.

Assign exactly one of these evaluation classes to each space:
Balcony, Bathroom, Bedroom, Cloakroom, Corridor, DiningRoom, ElectricalRoom,
ElevatorShaft, Entrance, Garden, Kitchen, LivingRoom, Stairwell, StorageRoom,
StudyRoom, WaterRoom.

Two spaces are neighbors only when a person can pass directly between them through a
visible door or opening. Neighbor relations must be symmetric and may only reference IDs
present in the response.

Return exactly this JSON shape:
{"spaces":[{"id":"Space_001","types":["Bedroom"],
"polygon":[[x,y],...],"neighbors":["Space_002"]}]}
Use unique sequential IDs and valid, closed, non-self-intersecting polygons. If no space is
visible, return {"spaces":[]}. Do not include explanation.
"""


PROMPT_V2 = PROMPT.replace(
    "Balcony, Bathroom, Bedroom, Cloakroom, Corridor, DiningRoom, ElectricalRoom,\n"
    "ElevatorShaft, Entrance, Garden, Kitchen, LivingRoom, Stairwell, StorageRoom,\n"
    "StudyRoom, WaterRoom.",
    "Balcony, Bathroom, Bedroom, Cloakroom, Corridor, DiningRoom, EquipmentRoom,\n"
    "ElevatorShaft, Entrance, Garden, Kitchen, LivingRoom, Stairwell, StorageRoom,\n"
    "StudyRoom, SunRoom, PublicCorridor, VentilationRoom.\n"
    "Corridor is indoor circulation only; shared indoor circulation is PublicCorridor.\n"
    "Do not label outdoor space as Corridor merely because people can walk through it.\n"
    "SunRoom is an enclosed sunroom. Water shafts, electrical shafts and combined\n"
    "water/electrical service rooms are EquipmentRoom; do not separate these classes."
)


class DirectVLMGraphGenerator:
    name = "VLMDirect"

    def __init__(self, *, llm_client=None, llm_model: str | None = None,
                 max_pages: int = 4, max_side: int = 1600, gateway=None,
                 dataset_version: str = "v1", strict: bool = False):
        self.max_pages = int(max_pages)
        self.max_side = int(max_side)
        self.prompt = PROMPT_V2 if dataset_version in {"v2", "v3"} else PROMPT
        self.gateway = gateway or VLMJsonGateway(llm_client, llm_model, strict=strict)

    def generate(self, input_path: str | Path) -> dict:
        images = prepare_images(input_path, max_pages=self.max_pages, max_side=self.max_side)
        payload = self.gateway.ask_json(self.prompt, images, system_prompt=SYSTEM_PROMPT,
                                        fallback={"spaces": []})
        return payload_to_jsonld(payload, frame_for_path(input_path))
