"""Optional upstream-only inputs for an offline regression. Never read final predictions."""

import hashlib
import json
from pathlib import Path
from src.io.svg_loader import load_svg
from src.io.svg_parser import parse_svg


def load_upstream(directory, source):
    source = Path(source)
    directory = Path(directory)
    record = json.loads((directory / (source.stem + ".json")).read_text("utf8"))
    tagged = directory / (source.stem + "_modified.svg")
    for path, key in [(source, "svg_sha256"), (tagged, "tagged_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != record[key]:
            raise ValueError(f"Upstream data does not correspond to {path.name}")
    elements = parse_svg(*load_svg(str(tagged)))
    return elements, record["raw"], record["css"], record["labels"]
