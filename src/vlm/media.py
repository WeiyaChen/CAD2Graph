"""Prepare PDF/PNG/SVG inputs for OpenAI-compatible vision APIs."""

from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from xml.etree import ElementTree

from PIL import Image


@dataclass(frozen=True)
class CoordinateFrame:
    """Map VLM coordinates in [0, 1], origin top-left, to drawing coordinates."""

    kind: str = "normalized"
    view_x: float = 0.0
    view_y: float = 0.0
    view_width: float = 1.0
    view_height: float = 1.0
    scale: float = 1.0
    drawing_y_reference: float | None = None

    def normalized_to_world(self, point: Sequence[float]) -> tuple[float, float]:
        x = min(1.0, max(0.0, float(point[0])))
        y = min(1.0, max(0.0, float(point[1])))
        if self.kind != "svg":
            return x, y
        svg_x = self.view_x + x * self.view_width
        svg_y = self.view_y + y * self.view_height
        reference = self.drawing_y_reference
        if reference is None:
            reference = self.view_y + self.view_height
        return svg_x / self.scale, (reference - svg_y) / self.scale


def frame_for_path(path: str | Path) -> CoordinateFrame:
    source = Path(path)
    if source.suffix.lower() != ".svg":
        return CoordinateFrame()
    root = ElementTree.parse(source).getroot()
    view = (root.attrib.get("viewBox") or "0 0 1 1").replace(",", " ").split()
    if len(view) != 4:
        view = ["0", "0", root.attrib.get("width", "1"), root.attrib.get("height", "1")]
    scale = float(root.attrib.get("scale", "1") or 1)
    return CoordinateFrame("svg", *(float(value) for value in view), scale=scale)


def _data_url(image: Image.Image, max_side: int) -> str:
    image = image.convert("RGB")
    if max(image.size) > max_side:
        ratio = max_side / max(image.size)
        image = image.resize(
            (max(1, round(image.width * ratio)), max(1, round(image.height * ratio))),
            Image.Resampling.LANCZOS,
        )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


def png_bytes_to_data_url(data: bytes, *, max_side: int = 1600) -> str:
    return _data_url(Image.open(io.BytesIO(data)), max_side)


def _render_svg_fallback(source: Path, *, view_override=None) -> bytes:
    """Render repository-style SVGs without a system Cairo installation."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from svgpathtools import svg2paths2

    paths, attributes, svg_attributes = svg2paths2(str(source))
    view = (svg_attributes.get("viewBox") or "0 0 1 1").replace(",", " ").split()
    vx, vy, width, height = view_override or tuple(float(value) for value in view)
    longest = max(width, height, 1e-9)
    figure = Figure(figsize=(10 * width / longest, 10 * height / longest), dpi=160,
                    facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for path, attrs in zip(paths, attributes):
        points = []
        for segment in path:
            samples = max(2, min(40, int(segment.length(error=1e-3) / 2) + 2))
            points.extend(segment.point(i / (samples - 1)) for i in range(samples))
        if not points:
            continue
        color = attrs.get("stroke") or "black"
        if color in {"none", "transparent"}:
            continue
        match = re.fullmatch(r"rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", color)
        if match:
            color = tuple(int(value) / 255.0 for value in match.groups())
        axis.plot([point.real for point in points], [point.imag for point in points],
                  color=color, linewidth=0.6)
    root = ElementTree.parse(source).getroot()
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1] != "text":
            continue
        content = "".join(node.itertext()).strip()
        if not content:
            continue
        try:
            axis.text(float(node.attrib.get("x", 0)), float(node.attrib.get("y", 0)), content,
                      fontsize=5, color=node.attrib.get("fill", "black"),
                      fontfamily="Microsoft YaHei", clip_on=True)
        except ValueError:
            continue
    axis.set_xlim(vx, vx + width)
    axis.set_ylim(vy + height, vy)
    axis.set_aspect("equal")
    axis.axis("off")
    figure.subplots_adjust(0, 0, 1, 1)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", facecolor="white", bbox_inches=None, pad_inches=0)
    return buffer.getvalue()


def prepare_images(path: str | Path, *, max_pages: int = 4, max_side: int = 1600) -> list[str]:
    """Return PNG data URLs. Optional renderers fail with actionable messages."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        return [_data_url(Image.open(source), max_side)]
    if suffix == ".svg":
        try:
            import cairosvg
            png = cairosvg.svg2png(url=str(source))
        except (ImportError, OSError):
            png = _render_svg_fallback(source)
        return [png_bytes_to_data_url(png, max_side=max_side)]
    if suffix == ".pdf":
        try:
            import fitz
        except ImportError as exc:
            raise RuntimeError("PDF VLM input requires PyMuPDF; install requirements.txt") from exc
        document = fitz.open(source)
        urls = []
        for page_number in range(min(max_pages, document.page_count)):
            page = document.load_page(page_number)
            pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            urls.append(png_bytes_to_data_url(pixmap.tobytes("png"), max_side=max_side))
        return urls
    raise ValueError("Unsupported VLM input format: %s" % suffix)
