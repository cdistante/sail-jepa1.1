"""SAIL-JEPA v1.1 • dissipative prediction and constrained maneuver selection."""
from .checkpoint import build_predictor, load_selector
from .sail_jepa import ObservationBatch, SailJEPABatch, SailJEPAConfig
from .sail_ph_model import PortHamiltonianSailJEPA
from .sail_port_hamiltonian import PortHamiltonianMetricTransition
from .sail_ph_sequential import select
from .projection import project

__all__ = ["build_predictor", "load_selector", "ObservationBatch", "SailJEPABatch",
           "SailJEPAConfig", "PortHamiltonianSailJEPA", "PortHamiltonianMetricTransition",
           "select", "project"]
