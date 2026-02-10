"""
Unit Tests for Utility Functions

Tests configuration loading, helper functions, and coordinate transforms.
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile
import yaml
import pickle

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_config, wrap_angle, years_to_2pi, twopi_to_years


@pytest.fixture
def test_config_file():
    """Create temporary test configuration file."""
    config = {
        'SIMULATION_PARAMETERS': {
            'integrator': 'ias15',
            'epsilon': 1.0e-12
        },
        'ASTEROID_ELEMENTS': {
            'name': 'TEST',
            'a': 1.0,
            'e': 0.1
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config, f)
        config_file = f.name
    
    yield config_file
    
    Path(config_file).unlink()


def test_config_loading(test_config_file):
    """Test configuration file loading."""
    config = load_config(test_config_file)
    
    assert config is not None
    assert 'SIMULATION_PARAMETERS' in config
    assert 'ASTEROID_ELEMENTS' in config
    assert config['SIMULATION_PARAMETERS']['integrator'] == 'ias15'
    assert config['ASTEROID_ELEMENTS']['a'] == 1.0


def test_config_missing_file():
    """Test error handling for missing config file."""
    with pytest.raises(FileNotFoundError):
        load_config('nonexistent_file.yaml')


def test_angle_wrapping_scalar():
    """Test angle wrapping with scalar values."""
    assert wrap_angle(3.5 * np.pi, -np.pi, np.pi) == pytest.approx(-0.5 * np.pi, abs=1e-10)
    assert wrap_angle(-3.5 * np.pi, -np.pi, np.pi) == pytest.approx(0.5 * np.pi, abs=1e-10)
    assert wrap_angle(0, -np.pi, np.pi) == pytest.approx(0, abs=1e-10)


def test_angle_wrapping_array():
    """Test angle wrapping with arrays."""
    angles = np.array([0, np.pi, 2*np.pi, 3*np.pi, -np.pi])
    wrapped = wrap_angle(angles, -np.pi, np.pi)
    
    assert wrapped[0] == pytest.approx(0, abs=1e-10)
    assert wrapped[1] == pytest.approx(np.pi, abs=1e-10)
    assert wrapped[2] == pytest.approx(0, abs=1e-10)
    assert wrapped[3] == pytest.approx(np.pi, abs=1e-10)
    assert wrapped[4] == pytest.approx(-np.pi, abs=1e-10)


def test_angle_wrapping_custom_range():
    """Test angle wrapping with custom range."""
    angle = 3 * np.pi
    wrapped = wrap_angle(angle, 0, 2*np.pi)
    assert 0 <= wrapped < 2*np.pi
    assert wrapped == pytest.approx(np.pi, abs=1e-10)


def test_years_to_2pi_conversion():
    """Test years to 2π units conversion."""
    years = 1.0
    result = years_to_2pi(years)
    assert result == pytest.approx(2 * np.pi, rel=1e-6)
    
    years_array = np.array([1.0, 10.0, 100.0])
    result_array = years_to_2pi(years_array)
    expected = 2 * np.pi * years_array
    np.testing.assert_allclose(result_array, expected, rtol=1e-6)


def test_twopi_to_years_conversion():
    """Test 2π units to years conversion."""
    twopi_time = 2 * np.pi
    result = twopi_to_years(twopi_time)
    assert result == pytest.approx(1.0, rel=1e-6)
    
    twopi_array = 2 * np.pi * np.array([1.0, 10.0, 100.0])
    result_array = twopi_to_years(twopi_array)
    expected = np.array([1.0, 10.0, 100.0])
    np.testing.assert_allclose(result_array, expected, rtol=1e-6)


def test_time_conversion_roundtrip():
    """Test roundtrip conversion years ↔ 2π units."""
    years = 123.456
    twopi_time = years_to_2pi(years)
    years_back = twopi_to_years(twopi_time)
    assert years_back == pytest.approx(years, rel=1e-10)


def test_angle_wrapping_edge_cases():
    """Test angle wrapping edge cases."""
    assert wrap_angle(np.pi, -np.pi, np.pi) == pytest.approx(np.pi, abs=1e-10)
    assert wrap_angle(-np.pi, -np.pi, np.pi) == pytest.approx(-np.pi, abs=1e-10)
    
    very_large = 100 * np.pi
    wrapped = wrap_angle(very_large, -np.pi, np.pi)
    assert -np.pi <= wrapped <= np.pi


def test_angle_wrapping_zero():
    """Test angle wrapping at zero."""
    assert wrap_angle(0, -np.pi, np.pi) == pytest.approx(0, abs=1e-10)
    assert wrap_angle(0, 0, 2*np.pi) == pytest.approx(0, abs=1e-10)


def test_config_nested_structure(test_config_file):
    """Test nested configuration access."""
    config = load_config(test_config_file)
    
    assert config['SIMULATION_PARAMETERS']['epsilon'] == 1.0e-12
    assert config['ASTEROID_ELEMENTS']['name'] == 'TEST'
    assert config['ASTEROID_ELEMENTS']['e'] == 0.1


def test_angle_array_shapes():
    """Test that angle wrapping preserves array shapes."""
    angles_1d = np.linspace(0, 10*np.pi, 100)
    wrapped_1d = wrap_angle(angles_1d, -np.pi, np.pi)
    assert wrapped_1d.shape == angles_1d.shape
    
    angles_2d = np.random.random((10, 20)) * 4 * np.pi
    wrapped_2d = wrap_angle(angles_2d, 0, 2*np.pi)
    assert wrapped_2d.shape == angles_2d.shape


def test_time_conversion_large_values():
    """Test time conversion with large values."""
    years_myr = 1e6
    twopi_time = years_to_2pi(years_myr)
    years_back = twopi_to_years(twopi_time)
    assert years_back == pytest.approx(years_myr, rel=1e-6)


def test_negative_time_conversion():
    """Test time conversion with negative values."""
    years = -1000.0
    twopi_time = years_to_2pi(years)
    assert twopi_time < 0
    years_back = twopi_to_years(twopi_time)
    assert years_back == pytest.approx(years, rel=1e-6)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
