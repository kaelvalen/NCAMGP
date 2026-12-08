"""Models for wildfire spread prediction: FC-NCA, Unconstrained NCA, and baselines."""

from src.models.baselines import PersistenceBaseline, RuleBasedCA, WildfireUNet
from src.models.fc_nca import FuelConservingNCA

__all__ = [
    "FuelConservingNCA",
    "PersistenceBaseline",
    "RuleBasedCA",
    "WildfireUNet",
]
