"""Models for wildfire spread prediction: FC-NCA, Unconstrained NCA, and baselines."""

from src.models.baselines import PersistenceBaseline, RuleBasedCA, WildfireUNet
from src.models.fc_nca import FuelConservingNCA
from src.models.hybrid_nca import ScarGatedHybridNCA
from src.models.tiling import TiledUNetWrapper

__all__ = [
    "FuelConservingNCA",
    "PersistenceBaseline",
    "RuleBasedCA",
    "ScarGatedHybridNCA",
    "TiledUNetWrapper",
    "WildfireUNet",
]
