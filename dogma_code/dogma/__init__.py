"""DOGMA conditional transport for cell graphs.

The local DOGMA assets are D0 static snapshots, with one D0+ weak-pseudotime
dataset.  This package therefore exposes a claim-guarded static transport
posterior rather than pretending that velocity or causal dynamics are
identifiable from those files.
"""

from .config import PipelineConfig

__all__ = ["PipelineConfig"]
__version__ = "0.1.0"
