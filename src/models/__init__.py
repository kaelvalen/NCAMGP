"""Models for wildfire spread prediction: FC-NCA, Unconstrained NCA, and baselines."""

from src.models.baselines import PersistenceBaseline, RuleBasedCA, WildfireUNet
from src.models.fc_nca import FuelConservingNCA
from src.models.fc_nca_v2 import (
    AnisotropicFCNCA,
    FuelConservingNCA8Fire,
    SpottingPyramid,
    SpottingWrappedFCNCA,
)
from src.models.hybrid_nca import AgnosticScarGatedHybridNCA, ScarGatedHybridNCA
from src.models.reachability import (
    PostHocReachabilityWrapper,
    TrainTimeReachabilityWrapper,
    geodesic_reachability_mask,
)
from src.models.tiling import TiledUNetWrapper

__all__ = [
    "AgnosticScarGatedHybridNCA",
    "AnisotropicFCNCA",
    "FuelConservingNCA",
    "FuelConservingNCA8Fire",
    "PersistenceBaseline",
    "PostHocReachabilityWrapper",
    "RuleBasedCA",
    "ScarGatedHybridNCA",
    "SpottingPyramid",
    "SpottingWrappedFCNCA",
    "TiledUNetWrapper",
    "TrainTimeReachabilityWrapper",
    "WildfireUNet",
    "geodesic_reachability_mask",
]
