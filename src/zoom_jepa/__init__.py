"""Track W (`H-W1`): Adaptive Coarse-to-Fine Recursive-Midpoint JEPA (`Zoom-JEPA`).

Purely learned, graph-free hierarchical latent planning benchmarked apples-to-apples
against Flat `LeWM + CEM` and `Short Hops, Long Plans` (`PAT-006`, arXiv:2612.11606)
on exact official frozen `LeWorldModel` checkpoints (`swm/PushT-v1`, `swm/TwoRoom-v1`).
"""

from zoom_jepa.models import (
    ConditionalMidpointFlow,
    DeterministicMSEMidpoint,
    QuasimetricStepDistance,
    train_midpoint_model,
    train_quasimetric_distance,
)
from zoom_jepa.planners import (
    FlatDirectPlanner,
    ShortHopsPAT006Planner,
    ZoomJEPAPlanner,
)

__all__ = [
    "QuasimetricStepDistance",
    "ConditionalMidpointFlow",
    "DeterministicMSEMidpoint",
    "train_quasimetric_distance",
    "train_midpoint_model",
    "FlatDirectPlanner",
    "ShortHopsPAT006Planner",
    "ZoomJEPAPlanner",
]
