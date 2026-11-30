"""
DDEP - Dipole-Driven Equilibrium Propagation
============================================

Package entry point. It re-exports the main public objects so that users can write::

    from ddep import CoupledDipole, DataLoader, TrackioPipeline

Package layout
--------------
- ``dipole.py``          : physical simulator (Coupled Dipole Method, CDM) and system geometry generator.
- ``DDEP.py``            : the learning algorithm (Equilibrium Propagation applied to the dipole system).
- ``WFShapin.py``        : wavefront-shaping model (finds the optimal input field for the system).
- ``dataloaders.py``     : datasets (XOR, MNIST, Fashion-MNIST) used to train the system.
- ``trackiopipeline.py`` : end-to-end experiment pipeline (dataset -> system -> model -> training -> logging).
- ``reporting.py``       : Plotly figures to monitor training and inspect learned weights.
- ``visualize.py``       : generic Plotly helper to draw a networkx graph.
"""

# Physical simulator of the coupled dipoles
from .dipole import CoupledDipole

# Plotly figures for live training curves and weight inspection
from .reporting import DebugFigure, WeightsFigure

# Factory function returning (train_dataset, test_dataset) for a given project
from .dataloaders import DataLoader

# Full experiment pipeline, tracked with trackio
from .trackiopipeline import TrackioPipeline

# Equilibrium Propagation for Driven Dipoles
from .DDEP import DDEP

# Names exported by "from ddep import *".
__all__ = ["DataLoader", "DDEP", "CoupledDipole", "DebugFigure", "WeightsFigure", "TrackioPipeline"]

# Default folder (relative to the notebooks) where datasets, systems and models are stored.
# The same constant is also redefined in trackiopipeline.py.
__artifacts_dir__ = "../notebooks/artifacts/"
