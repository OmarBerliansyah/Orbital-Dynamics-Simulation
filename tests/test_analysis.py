"""
Unit Tests for Analysis Module

Tests orbital element extraction, derived parameters, and transition detection.
"""

import pytest
import numpy as np
import rebound
from pathlib import Path
import tempfile

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analysis import (
    OrbitAnalyzer,
    TransitionDetector,
    classify_nea,
    classify_coorbital_config,
    wrap_angle,
    calculate_tisserand,
    transform_to_corotating
)


def test_nea_classification():
    """Test NEA classification logic."""
    assert classify_nea(1.05, 0.05) == "Amor"
    assert classify_nea(1.05, 0.15) == "Apollo"
    assert classify_nea(0.95, 0.05) == "Aten"
    assert classify_nea(0.75, 0.01) == "Atira"
    assert classify_nea(2.5, 0.1) == "Main Belt / Other"


def test_nea_classification_boundaries():
    """Test NEA classification at boundaries."""
    assert classify_nea(1.0, 0.1) == "Apollo"
    assert classify_nea(1.0, 0.0) == "Amor"
    
    q_test = 1.017
    e_test = 1 - q_test / 1.05
    result = classify_nea(1.05, e_test)
    assert result in ["Apollo", "Amor"]


def test_coorbital_classification():
    """Test co-orbital configuration classification."""
    lambda_qs = np.linspace(-20, 20, 100)
    result_qs = classify_coorbital_config(lambda_qs)
    assert "Quasi-Satellite" in result_qs
    
    lambda_hs_narrow = np.linspace(-80, 80, 100)
    result_hs_narrow = classify_coorbital_config(lambda_hs_narrow)
    assert "Horseshoe" in result_hs_narrow
    
    lambda_hs_wide = np.linspace(-150, 150, 100)
    result_hs_wide = classify_coorbital_config(lambda_hs_wide)
    assert "Horseshoe" in result_hs_wide
    
    lambda_circ = np.linspace(-180, 180, 100)
    result_circ = classify_coorbital_config(lambda_circ)
    assert "Passing" in result_circ or "Circulation" in result_circ


def test_angle_wrapping():
    """Test angle wrapping functions."""
    assert wrap_angle(3.5 * np.pi, -np.pi, np.pi) == pytest.approx(-0.5 * np.pi, abs=1e-10)
    assert wrap_angle(-3.5 * np.pi, -np.pi, np.pi) == pytest.approx(0.5 * np.pi, abs=1e-10)
    
    assert wrap_angle(0, -np.pi, np.pi) == pytest.approx(0, abs=1e-10)
    assert wrap_angle(2 * np.pi, 0, 2 * np.pi) == pytest.approx(0, abs=1e-10)
    
    angles = np.array([np.pi, 2 * np.pi, 3 * np.pi])
    wrapped = wrap_angle(angles, -np.pi, np.pi)
    assert wrapped[0] == pytest.approx(np.pi, abs=1e-10)
    assert wrapped[1] == pytest.approx(0, abs=1e-10)
    assert wrapped[2] == pytest.approx(np.pi, abs=1e-10)


def test_tisserand_calculation():
    """Test Tisserand parameter calculation."""
    a = 1.0
    e = 0.1
    inc = np.radians(2.0)
    a_earth = 1.0
    
    T = calculate_tisserand(a, e, inc, a_earth)
    
    expected = (a_earth / a) + 2 * np.sqrt((a / a_earth) * (1 - e**2)) * np.cos(inc)
    assert T == pytest.approx(expected, rel=1e-6)
    
    a_arr = np.array([1.0, 1.05, 0.95])
    e_arr = np.array([0.1, 0.15, 0.05])
    inc_arr = np.radians(np.array([2.0, 3.0, 1.0]))
    
    T_arr = calculate_tisserand(a_arr, e_arr, inc_arr, a_earth)
    assert len(T_arr) == 3
    assert all(T_arr > 2.5)
    assert all(T_arr < 3.5)


def test_corotating_transform():
    """Test co-rotating frame transformation."""
    x_ast = 1.1
    y_ast = 0.0
    x_earth = 1.0
    y_earth = 0.0
    lambda_earth = 0.0
    
    x_rot, y_rot = transform_to_corotating(x_ast, y_ast, x_earth, y_earth, lambda_earth)
    
    assert x_rot == pytest.approx(0.1, abs=1e-10)
    assert y_rot == pytest.approx(0.0, abs=1e-10)
    
    lambda_earth_90 = np.pi / 2
    x_rot_90, y_rot_90 = transform_to_corotating(x_ast, y_ast, x_earth, y_earth, lambda_earth_90)
    assert x_rot_90 == pytest.approx(0.0, abs=1e-6)
    assert y_rot_90 == pytest.approx(-0.1, abs=1e-6)


def test_corotating_transform_arrays():
    """Test co-rotating transform with arrays."""
    n = 10
    x_ast = np.ones(n) * 1.1
    y_ast = np.zeros(n)
    x_earth = np.ones(n)
    y_earth = np.zeros(n)
    lambda_earth = np.linspace(0, 2 * np.pi, n)
    
    x_rot, y_rot = transform_to_corotating(x_ast, y_ast, x_earth, y_earth, lambda_earth)
    
    assert len(x_rot) == n
    assert len(y_rot) == n
    
    r_rot = np.sqrt(x_rot**2 + y_rot**2)
    assert all(r_rot == pytest.approx(0.1, abs=1e-6))


@pytest.fixture
def mock_simulation_archive():
    """Create mock simulation archive for testing."""
    sim = rebound.Simulation()
    sim.add(m=1.0, hash="Sun")
    sim.add(m=3e-6, a=1.0, e=0.0167, inc=0, hash="Earth")
    sim.add(m=0, a=1.0, e=0.1, inc=np.radians(2.0), hash="2025PN7_nominal")
    sim.add(m=0, a=1.001, e=0.101, inc=np.radians(2.1), hash="2025PN7_clone00")
    sim.add(m=0, a=0.999, e=0.099, inc=np.radians(1.9), hash="2025PN7_clone01")
    
    with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
        output_file = f.name
    
    sim.automateSimulationarchive(output_file, interval=2*np.pi*10, deletefile=True)
    
    for i in range(5):
        sim.integrate(sim.t + 2*np.pi*10)
    
    yield output_file
    
    if Path(output_file).exists():
        Path(output_file).unlink()


def test_orbital_element_extraction(mock_simulation_archive):
    """Test extraction from archive."""
    analyzer = OrbitAnalyzer(
        mock_simulation_archive,
        mock_simulation_archive,
        n_clones=2
    )
    
    data = analyzer.extract_orbital_elements_with_clones()
    
    assert 'time' in data
    assert 'a_nominal' in data
    assert 'a_clones' in data
    assert 'a_mean' in data
    assert 'a_std' in data
    
    assert data['a_clones'].shape[0] == 2
    assert len(data['time']) == len(analyzer.sa)


def test_derived_parameter_structure(mock_simulation_archive):
    """Test derived parameter calculation structure."""
    analyzer = OrbitAnalyzer(
        mock_simulation_archive,
        mock_simulation_archive,
        n_clones=2
    )
    
    ast_data = analyzer.extract_orbital_elements_with_clones()
    earth_data = analyzer.extract_earth_elements()
    derived = analyzer.calculate_derived_parameters_with_clones(ast_data, earth_data)
    
    expected_keys = [
        'q_nominal', 'q_clones', 'q_mean', 'q_std',
        'lambda_r_nominal', 'lambda_r_clones',
        'T_earth_nominal', 'T_earth_clones',
        'd_earth_nominal', 'd_earth_clones'
    ]
    
    for key in expected_keys:
        assert key in derived, f"Missing key: {key}"


def test_transition_detector_initialization(mock_simulation_archive):
    """Test TransitionDetector initialization."""
    analyzer = OrbitAnalyzer(
        mock_simulation_archive,
        mock_simulation_archive,
        n_clones=2
    )
    
    ast_data = analyzer.extract_orbital_elements_with_clones()
    earth_data = analyzer.extract_earth_elements()
    derived = analyzer.calculate_derived_parameters_with_clones(ast_data, earth_data)
    
    detector = TransitionDetector(ast_data, earth_data, derived, n_clones=2)
    
    assert detector.n_clones == 2
    assert detector.ast is not None
    assert detector.earth is not None
    assert detector.derived is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
