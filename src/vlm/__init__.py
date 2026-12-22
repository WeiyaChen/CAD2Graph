"""Vision-language-model baselines for CAD2Graph.

The package deliberately keeps VLM baselines separate from the proposed structured
pipeline.  Stage adapters live in :mod:`src.spatial.contours.vlm` and
:mod:`src.spatial.classifiers.vlm`; :class:`DirectVLMGraphGenerator` bypasses both
stages and produces JSON-LD directly for the end-to-end comparison.
"""

from .direct import DirectVLMGraphGenerator
from .gateway import VLMJsonGateway

__all__ = ["DirectVLMGraphGenerator", "VLMJsonGateway"]
