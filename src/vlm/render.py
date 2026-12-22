"""Deterministic contour-ID overlay for the stage-2 VLM baseline."""

from __future__ import annotations

import io
from typing import Sequence

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from shapely.geometry import Polygon

from src.spatial.domain import SpatialContour, TextAnnotation
from .media import png_bytes_to_data_url


def contour_overlay_data_url(
    contours: Sequence[SpatialContour], texts: Sequence[TextAnnotation]
) -> str:
    figure = Figure(figsize=(10, 10), dpi=140)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for index, contour in enumerate(contours):
        if len(contour.geometry) < 3:
            continue
        poly = Polygon(contour.geometry)
        x, y = poly.exterior.xy
        axis.fill(x, y, alpha=0.12)
        axis.plot(x, y, color="black", linewidth=1.2)
        center = poly.representative_point()
        axis.text(center.x, center.y, contour.id, ha="center", va="center", fontsize=8,
                  bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"})
    for item in texts:
        if len(item.point) < 2:
            continue
        axis.text(float(item.point[0]), float(item.point[1]), str(item.raw_text), color="#b00020",
                  fontsize=7, ha="center", va="center", fontfamily="Microsoft YaHei")
    axis.set_aspect("equal")
    axis.axis("off")
    figure.tight_layout(pad=0.1)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", bbox_inches="tight", pad_inches=0.02)
    return png_bytes_to_data_url(buffer.getvalue())
