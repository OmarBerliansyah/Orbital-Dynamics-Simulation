"""
Unit Tests for Integration Module

Tests REBOUND setup, particle addition, and integration functionality.
"""

import pytest
import numpy as np
import rebound
from pathlib import Path
import tempfile
import yaml
import pickle

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.integration import OrbitalSimulation


@pytest.fixture
def test_config():
    """Create minimal test configuration."""
    config = {
        'SIMULATION_PARAMETERS': {
            'integrator': 'ias15',
            'epsilon': 1.0e-12,
            'min_dt': 0.017214206,
            't_forward': 2 * np.pi * 100,
            't_backward': -2 * np.pi * 100,
            'pencatatan': 2 * np.pi * 10
        },
        'INITIAL_CONDITIONS': {
            'epoch_jd': 2461000.5,
            'epoch_calendar': '2025-Nov-21.0 TDB',
            'data_source': 'JPL SBDB',
            'reference_frame': 'heliocentric IAU76/J2000 ecliptic'
        },
        'ASTEROID_ELEMENTS': {
            'name': '2025 PN7',
            'a': 1.000989691116769,
            'e': 0.1079300622163035,
            'inc': 1.975540282067409,
            'Omega': 112.2503710513156,
            'omega': 79.88819471004052,
            'M': 217.2302462992091
        },
        'CLONE_PARAMETERS': {
            'enabled': True,
            'n_clones': 2,
            'sigma_multiplier': 3.0,
            'uncertainties': {
                'a': 2.0383e-8,
                'e': 1.8632e-7,
                'inc': 1.3134e-5,
                'Omega': 1.3566e-5,
                'omega': 1.9224e-5,
                'M': 4.5134e-5
            }
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config, f)
        config_file = f.name
    
    yield config_file
    
    Path(config_file).unlink()


@pytest.fixture
def mock_initial_conditions():
    """Create mock initial conditions."""
    ic = {
        'planets': {
            'Mercury': {'x': 0.3, 'y': 0.0, 'z': 0.0, 'vx': 0.0, 'vy': 1.6, 'vz': 0.0, 'mass': 1.66e-7},
            'Venus': {'x': 0.7, 'y': 0.0, 'z': 0.0, 'vx': 0.0, 'vy': 1.2, 'vz': 0.0, 'mass': 2.45e-6},
            'Earth': {'x': 1.0, 'y': 0.0, 'z': 0.0, 'vx': 0.0, 'vy': 1.0, 'vz': 0.0, 'mass': 3.00e-6},
            'Mars': {'x': 1.5, 'y': 0.0, 'z': 0.0, 'vx': 0.0, 'vy': 0.8, 'vz': 0.0, 'mass': 3.23e-7},
            'Jupiter': {'x': 5.2, 'y': 0.0, 'z': 0.0, 'vx': 0.0, 'vy': 0.4, 'vz': 0.0, 'mass': 9.55e-4},
            'Saturn': {'x': 9.5, 'y': 0.0, 'z': 0.0, 'vx': 0.0, 'vy': 0.3, 'vz': 0.0, 'mass': 2.86e-4},
            'Uranus': {'x': 19.2, 'y': 0.0, 'z': 0.0, 'vx': 0.0, 'vy': 0.2, 'vz': 0.0, 'mass': 4.37e-5},
            'Neptune': {'x': 30.1, 'y': 0.0, 'z': 0.0, 'vx': 0.0, 'vy': 0.17, 'vz': 0.0, 'mass': 5.15e-5}
        },
        'moon': {'x': 1.0026, 'y': 0.0, 'z': 0.0, 'vx': 0.0, 'vy': 1.03, 'vz': 0.0, 'mass': 3.69e-8},
        'asteroid_elements': {
            'a': 1.000989691116769,
            'e': 0.1079300622163035,
            'inc': 0.034479853,
            'Omega': 1.959636587,
            'omega': 1.394055876,
            'M': 3.791456478
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='wb', suffix='.pkl', delete=False) as f:
        pickle.dump(ic, f)
        ic_file = f.name
    
    yield ic_file
    
    Path(ic_file).unlink()


def test_rebound_setup(test_config):
    """Test REBOUND simulation initialization."""
    sim_obj = OrbitalSimulation(test_config)
    
    assert sim_obj.config is not None
    assert sim_obj.config['SIMULATION_PARAMETERS']['integrator'] == 'ias15'
    assert sim_obj.config['CLONE_PARAMETERS']['n_clones'] == 2


def test_particle_addition(test_config, mock_initial_conditions):
    """Test adding particles from initial conditions."""
    sim_obj = OrbitalSimulation(test_config)
    sim_obj.add_particles_from_horizons(mock_initial_conditions)
    
    expected_particles = 1 + 8 + 1 + 1 + 2
    assert sim_obj.sim.N == expected_particles
    
    particle_names = ['Sun', 'Mercury', 'Venus', 'Earth', 'Mars', 
                     'Jupiter', 'Saturn', 'Uranus', 'Neptune', 'Moon',
                     '2025PN7_nominal', '2025PN7_clone00', '2025PN7_clone01']
    
    for name in particle_names:
        try:
            p = sim_obj.sim.particles[name]
            assert p is not None
        except:
            pytest.fail(f"Particle {name} not found")


def test_integrator_parameters(test_config, mock_initial_conditions):
    """Test IAS15 parameter settings."""
    sim_obj = OrbitalSimulation(test_config)
    sim_obj.add_particles_from_horizons(mock_initial_conditions)
    sim_obj.setup_integrator()
    
    assert sim_obj.sim.integrator == 'ias15'
    assert sim_obj.sim.ri_ias15.epsilon == 1.0e-12
    assert sim_obj.sim.ri_ias15.min_dt == pytest.approx(0.017214206, rel=1e-6)


def test_clone_generation(test_config):
    """Test clone initial condition generation."""
    sim_obj = OrbitalSimulation(test_config)
    
    clones = sim_obj.generate_clone_initial_conditions()
    
    assert len(clones) == 2
    
    for clone in clones:
        assert 'a' in clone
        assert 'e' in clone
        assert 'inc' in clone
        assert 'Omega' in clone
        assert 'omega' in clone
        assert 'M' in clone
    
    nominal_a = sim_obj.config['ASTEROID_ELEMENTS']['a']
    sigma_a = sim_obj.config['CLONE_PARAMETERS']['uncertainties']['a']
    
    for clone in clones:
        assert abs(clone['a'] - nominal_a) <= 3 * sigma_a * 1.5


def test_short_integration(test_config, mock_initial_conditions):
    """Test short integration completes successfully."""
    sim_obj = OrbitalSimulation(test_config)
    sim_obj.add_particles_from_horizons(mock_initial_conditions)
    sim_obj.setup_integrator()
    
    with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
        output_file = f.name
    
    try:
        t_final = 2 * np.pi * 10
        pencatatan = 2 * np.pi * 2
        
        stats = sim_obj.integrate_forward(
            t_final=t_final,
            pencatatan=pencatatan,
            output_file=output_file
        )
        
        assert 'energy_error' in stats
        assert 'angular_momentum_error' in stats
        assert stats['energy_error'] < 1e-8
        assert stats['angular_momentum_error'] < 1e-8
        
        sa = rebound.Simulationarchive(output_file)
        assert len(sa) > 0
        
    finally:
        if Path(output_file).exists():
            Path(output_file).unlink()


def test_conservation_initial_values(test_config, mock_initial_conditions):
    """Test initial energy and momentum calculation."""
    sim_obj = OrbitalSimulation(test_config)
    sim_obj.add_particles_from_horizons(mock_initial_conditions)
    sim_obj.setup_integrator()
    
    sim_obj.initial_energy = sim_obj.sim.energy()
    sim_obj.initial_angular_momentum = np.array([
        sim_obj.sim.angular_momentum()[i] for i in range(3)
    ])
    
    assert sim_obj.initial_energy != 0
    assert np.linalg.norm(sim_obj.initial_angular_momentum) > 0


def test_particle_hashes(test_config, mock_initial_conditions):
    """Test particle hash naming convention."""
    sim_obj = OrbitalSimulation(test_config)
    sim_obj.add_particles_from_horizons(mock_initial_conditions)
    
    assert sim_obj.sim.particles['2025PN7_nominal'] is not None
    
    for i in range(2):
        hash_name = f'2025PN7_clone{i:02d}'
        assert sim_obj.sim.particles[hash_name] is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
