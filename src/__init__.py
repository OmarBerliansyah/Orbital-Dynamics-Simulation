"""
2025 PN7 Orbital Dynamics Simulation Package

This package provides tools for simulating the orbital dynamics of
asteroid 2025 PN7 with uncertainty quantification using clone analysis.

Modules
-------
integration
    N-body integration with REBOUND
analysis
    Data analysis and transition detection
visualization
    Publication-quality plotting
utils
    Helper functions and utilities
horizon_fetch
    JPL HORIZONS data fetching

Author: Orbital Dynamics Team
Date: January 2026
Version: 1.0.0
"""

__version__ = '1.0.0'
__author__ = 'Orbital Dynamics Team'

# Import key classes and functions for convenience
try:
    from .integration import OrbitalSimulation
    from .utils import load_config, wrap_angle, years_to_2pi, twopi_to_years
except ImportError:
    # Allow module to be imported even if dependencies aren't installed yet
    pass

__all__ = [
    'OrbitalSimulation',
    'load_config',
    'wrap_angle',
    'years_to_2pi',
    'twopi_to_years',
]
