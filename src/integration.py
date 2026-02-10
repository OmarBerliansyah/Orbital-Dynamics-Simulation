"""
Orbital Integration Module for 2025 PN7 Simulation

This module provides the OrbitalSimulation class for N-body integration
with clone-based uncertainty quantification using REBOUND.

Author: Orbital Dynamics Team
Date: January 2026
"""

import numpy as np
import rebound
import yaml
import pickle
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import os

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class OrbitalSimulation:
    """
    N-body orbital dynamics simulation with clone-based uncertainty quantification.
    
    This class handles the integration of asteroid 2025 PN7 along with
    30 clone trajectories to quantify orbital uncertainty over ±1 million years.
    
    Attributes
    ----------
    config : dict
        Configuration dictionary loaded from YAML file
    sim : rebound.Simulation
        REBOUND simulation object
    initial_energy : float
        Initial total energy of the system
    initial_angular_momentum : np.ndarray
        Initial total angular momentum vector [Lx, Ly, Lz]
    n_clones : int
        Number of clone trajectories
    """
    
    def __init__(self, config_path: str = 'config/simulation_config.yaml'):
        """
        Initialize simulation from configuration file.
        
        Parameters
        ----------
        config_path : str
            Path to YAML configuration file
        """
        logger.info(f"Initializing OrbitalSimulation from {config_path}")
        
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Initialize REBOUND simulation
        self.sim = None
        self.initial_energy = None
        self.initial_angular_momentum = None
        
        # Store clone parameters
        self.n_clones = self.config['CLONE_PARAMETERS']['n_clones']
        self.clone_enabled = self.config['CLONE_PARAMETERS']['enabled']
        
        logger.info(f"Configuration loaded. Clone analysis: {self.clone_enabled}")
        logger.info(f"Number of clones: {self.n_clones}")
    
    def _load_config(self, config_path: str) -> dict:
        """
        Load configuration from YAML file.
        
        Parameters
        ----------
        config_path : str
            Path to configuration file
            
        Returns
        -------
        dict
            Configuration dictionary
        """
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info("Configuration file loaded successfully")
            return config
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            raise
    
    def generate_clone_initial_conditions(self) -> List[Dict[str, float]]:
        if not self.clone_enabled:
            return []
        
        logger.info(f"Generating {self.n_clones} clones...")
        
        nominal = self.config['ASTEROID_ELEMENTS']
        uncert = self.config['CLONE_PARAMETERS']['uncertainties']
        sigma_mult = self.config['CLONE_PARAMETERS']['sigma_multiplier']
        
        np.random.seed(42)
        clones = []
        
        for i in range(self.n_clones):
            clone = {
                key: np.random.normal(nominal[key], sigma_mult * uncert[key])
                for key in ['a', 'e', 'inc', 'Omega', 'omega', 'M']
            }
            clones.append(clone)
        
        logger.info(f"Generated {len(clones)} clones")
        return clones
    
    def add_particles_from_horizons(self, initial_conditions_file: str) -> None:
        logger.info(f"Loading initial conditions from {initial_conditions_file}")
        
        self.sim = rebound.Simulation()
        
        try:
            with open(initial_conditions_file, 'rb') as f:
                ic_data = pickle.load(f)
            
            logger.info("Initial conditions loaded successfully")
            
            logger.info("Adding Sun...")
            self.sim.add(m=1.0, hash="Sun")
            
            planets = ['Mercury', 'Venus', 'Earth', 'Mars', 
                      'Jupiter', 'Saturn', 'Uranus', 'Neptune']
            
            for planet in planets:
                if planet in ic_data:
                    p_data = ic_data[planet]
                    logger.info(f"Adding {planet}...")
                    self.sim.add(
                        m=p_data.get('mass', 0.0),
                        x=p_data['x'], y=p_data['y'], z=p_data['z'],
                        vx=p_data['vx'], vy=p_data['vy'], vz=p_data['vz'],
                        hash=planet
                    )
            
            if 'Moon' in ic_data:
                logger.info("Adding Moon...")
                moon_data = ic_data['Moon']
                self.sim.add(
                    m=moon_data.get('mass', 0.0),
                    x=moon_data['x'], y=moon_data['y'], z=moon_data['z'],
                    vx=moon_data['vx'], vy=moon_data['vy'], vz=moon_data['vz'],
                    hash="Moon"
                )
            
            logger.info("Adding asteroid nominal trajectory (2025 PN7)...")
            nominal = self.config['ASTEROID_ELEMENTS']
            
            self.sim.add(
                m=0.0,
                a=nominal['a'],
                e=nominal['e'],
                inc=np.radians(nominal['inc']),
                Omega=np.radians(nominal['Omega']),
                omega=np.radians(nominal['omega']),
                M=np.radians(nominal['M']),
                hash="2025PN7_nominal"
            )
            
            if self.clone_enabled:
                logger.info(f"Adding {self.n_clones} clone trajectories...")
                clones = self.generate_clone_initial_conditions()
                
                for i, clone_elements in enumerate(clones):
                    self.sim.add(
                        m=0.0,
                        a=clone_elements['a'],
                        e=clone_elements['e'],
                        inc=np.radians(clone_elements['inc']),
                        Omega=np.radians(clone_elements['Omega']),
                        omega=np.radians(clone_elements['omega']),
                        M=np.radians(clone_elements['M']),
                        hash=f"2025PN7_clone{i:02d}"
                    )
                
                logger.info(f"Successfully added {self.n_clones} clones")
            
            n_particles = self.sim.N
            expected_particles = 10 + (1 if self.clone_enabled else 0) + (self.n_clones if self.clone_enabled else 0)
            logger.info(f"Total particles in simulation: {n_particles}")
            logger.info(f"Expected: {expected_particles} (Sun + 8 planets + Moon + asteroid nominal + {self.n_clones} clones)")
            
            if n_particles != expected_particles:
                logger.warning(f"Particle count mismatch! Expected {expected_particles}, got {n_particles}")
            
        except Exception as e:
            logger.error(f"Failed to add particles: {e}")
            raise
    
    def setup_integrator(self) -> None:
        if self.sim is None:
            raise RuntimeError("Simulation not initialized. Call add_particles_from_horizons() first.")
        
        logger.info("Setting up IAS15 integrator...")
        
        sim_params = self.config['SIMULATION_PARAMETERS']
        
        self.sim.integrator = sim_params['integrator']
        logger.info(f"Integrator: {self.sim.integrator}")
        
        self.sim.ri_ias15.epsilon = sim_params['epsilon']
        self.sim.ri_ias15.min_dt = sim_params['min_dt']
        
        logger.info(f"Epsilon: {self.sim.ri_ias15.epsilon:.2e}")
        logger.info(f"Minimum timestep: {self.sim.ri_ias15.min_dt:.6f} (2π year units)")
        
        self.sim.move_to_com()
        logger.info("Moved simulation to center of mass frame")
        
        self.initial_energy = self.sim.energy()
        L = self.sim.angular_momentum()
        self.initial_angular_momentum = np.array([L[0], L[1], L[2]])
        
        logger.info(f"Initial energy: {self.initial_energy:.15e}")
        logger.info(f"Initial angular momentum: {self.initial_angular_momentum}")
        
        logger.info("Integrator setup complete")
    
    def integrate_forward(self, 
                         t_final: Optional[float] = None,
                         pencatatan: Optional[float] = None,
                         output_file: str = 'data/processed/sim_forward.bin') -> Dict:
        if self.sim is None:
            raise RuntimeError("Simulation not initialized. Call setup_integrator() first.")
        
        # Get parameters
        if t_final is None:
            t_final = self.config['SIMULATION_PARAMETERS']['t_forward']
        if pencatatan is None:
            pencatatan = self.config['SIMULATION_PARAMETERS']['pencatatan']
        
        assert t_final is not None and pencatatan is not None
        
        logger.info("=" * 70)
        logger.info("FORWARD INTEGRATION")
        logger.info("=" * 70)
        logger.info(f"Time range: 0 → {t_final/(2*np.pi):.0f} years")
        logger.info(f"Save interval: {pencatatan/(2*np.pi):.0f} years")
        logger.info(f"Output file: {output_file}")
        
        # Create output directory if needed
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize simulation archive
        self.sim.save_to_file(output_file, interval=pencatatan, delete_file=True)
        
        # Calculate number of steps
        n_steps = int(t_final / pencatatan)
        
        # Progress bar
        logger.info(f"Starting integration ({n_steps} snapshots)...")
        
        import time
        start_time = time.time()
        
        with tqdm(total=n_steps, desc="Forward integration", 
                  unit="snapshot", mininterval=10.0) as pbar:
            
            for i in range(n_steps):
                t_target = (i + 1) * pencatatan
                
                try:
                    self.sim.integrate(t_target, exact_finish_time=0)
                    pbar.update(1)
                    
                    # Periodic progress update (every 10%)
                    if (i + 1) % max(1, n_steps // 10) == 0:
                        errors = self.get_conservation_errors()
                        pbar.set_postfix({
                            'E_err': f"{errors['energy_error']:.2e}",
                            'L_err': f"{errors['ang_mom_error']:.2e}"
                        })
                
                except Exception as e:
                    logger.error(f"Integration failed at t={t_target/(2*np.pi):.0f} years: {e}")
                    raise
        
        end_time = time.time()
        runtime = end_time - start_time
        
        # Final statistics
        errors = self.get_conservation_errors()
        
        logger.info("=" * 70)
        logger.info("FORWARD INTEGRATION COMPLETE")
        logger.info("=" * 70)
        logger.info(f"Final time: {self.sim.t/(2*np.pi):.0f} years")
        logger.info(f"Energy error: {errors['energy_error']:.2e}")
        logger.info(f"Angular momentum error: {errors['ang_mom_error']:.2e}")
        logger.info(f"Runtime: {runtime/3600:.2f} hours")
        logger.info(f"Archive saved to: {output_file}")
        
        return {
            'energy_error': errors['energy_error'],
            'ang_mom_error': errors['ang_mom_error'],
            'n_particles': self.sim.N,
            'runtime': runtime,
            'final_time': self.sim.t
        }
    
    def integrate_backward(self,
                          t_final: Optional[float] = None,
                          pencatatan: Optional[float] = None,
                          output_file: str = 'data/processed/sim_backward.bin') -> Dict:
        """
        Integrate backward in time with progress monitoring.
        
        Parameters
        ----------
        t_final : float, optional
            Final integration time in 2π year units (negative for backward).
            If None, uses value from config.
        pencatatan : float, optional
            Snapshot save interval in 2π year units.
            If None, uses value from config.
        output_file : str
            Path to save simulation archive
            
        Returns
        -------
        dict
            Summary statistics (same as integrate_forward)
        """
        if self.sim is None:
            raise RuntimeError("Simulation not initialized. Call setup_integrator() first.")
        
        # Get parameters
        if t_final is None:
            t_final = self.config['SIMULATION_PARAMETERS']['t_backward']
        if pencatatan is None:
            pencatatan = self.config['SIMULATION_PARAMETERS']['pencatatan']
        
        # Type assertions for mypy/pylance
        assert t_final is not None and pencatatan is not None
        
        # For backward integration, pencatatan should be negative
        pencatatan_backward = abs(pencatatan)
    
        logger.info("=" * 70)
        logger.info("BACKWARD INTEGRATION")
        logger.info("=" * 70)
        logger.info(f"Time range: 0 → {t_final/(2*np.pi):.0f} years")
        logger.info(f"Save interval: {pencatatan_backward/(2*np.pi):.0f} years")
        logger.info(f"Output file: {output_file}")
        
        # Create output directory if needed
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize simulation archive for backward integration
        self.sim.save_to_file(output_file, interval=pencatatan_backward, delete_file=False)
        
        # Calculate number of steps
        n_steps = int(abs(t_final) / abs(pencatatan))
        
        logger.info(f"Starting integration ({n_steps} snapshots)...")
        
        import time
        start_time = time.time()
        
        with tqdm(total=n_steps, desc="Backward integration",
                  unit="snapshot", mininterval=10.0) as pbar:
            
            for i in range(n_steps):
                t_target = -(i + 1) * abs(pencatatan)
                
                try:
                    self.sim.integrate(t_target, exact_finish_time=0)
                    pbar.update(1)
                    
                    # Periodic progress update
                    if (i + 1) % max(1, n_steps // 10) == 0:
                        errors = self.get_conservation_errors()
                        pbar.set_postfix({
                            'E_err': f"{errors['energy_error']:.2e}",
                            'L_err': f"{errors['ang_mom_error']:.2e}"
                        })
                
                except Exception as e:
                    logger.error(f"Integration failed at t={t_target/(2*np.pi):.0f} years: {e}")
                    raise
        
        end_time = time.time()
        runtime = end_time - start_time
        
        # Final statistics
        errors = self.get_conservation_errors()
        
        logger.info("=" * 70)
        logger.info("BACKWARD INTEGRATION COMPLETE")
        logger.info("=" * 70)
        logger.info(f"Final time: {self.sim.t/(2*np.pi):.0f} years")
        logger.info(f"Energy error: {errors['energy_error']:.2e}")
        logger.info(f"Angular momentum error: {errors['ang_mom_error']:.2e}")
        logger.info(f"Runtime: {runtime/3600:.2f} hours")
        logger.info(f"Archive saved to: {output_file}")
        
        return {
            'energy_error': errors['energy_error'],
            'ang_mom_error': errors['ang_mom_error'],
            'n_particles': self.sim.N,
            'runtime': runtime,
            'final_time': self.sim.t
        }
    
    def get_conservation_errors(self) -> Dict[str, float]:
        """
        Calculate energy and angular momentum conservation errors.
        
        Returns
        -------
        dict
            Dictionary containing:
            - energy_error: |ΔE/E₀|
            - ang_mom_error: |ΔL/L₀|
        """
        if self.sim is None:
            raise RuntimeError("Simulation not initialized")
        
        # Current energy and angular momentum
        current_energy = self.sim.energy()
        L_current = self.sim.angular_momentum()
        current_ang_mom = np.sqrt(L_current[0]**2 + L_current[1]**2 + L_current[2]**2)
        
        # Initial values
        initial_ang_mom = np.linalg.norm(self.initial_angular_momentum)
        
        # Calculate relative errors
        energy_error = abs((current_energy - self.initial_energy) / self.initial_energy)
        ang_mom_error = abs((current_ang_mom - initial_ang_mom) / initial_ang_mom)
        
        return {
            'energy_error': energy_error,
            'ang_mom_error': ang_mom_error
        }
    
    def integrate_with_monitoring(self,
                                  t_final: float,
                                  pencatatan: float,
                                  output_file: str,
                                  checkpoint_interval: float = 6.283185e5) -> Dict:
        """
        Integrate with progress bar and periodic checkpoints.
        
        This method provides more robust integration for very long runs
        by saving checkpoints that can be used to resume if interrupted.
        
        Parameters
        ----------
        t_final : float
            Final integration time (2π year units)
        pencatatan : float
            Snapshot save interval (2π year units)
        output_file : str
            Path to save simulation archive
        checkpoint_interval : float
            Save checkpoint every N time units (default: 100k years)
            
        Returns
        -------
        dict
            Summary statistics
        """
        if self.sim is None:
            raise RuntimeError("Simulation not initialized")
        
        logger.info("=" * 70)
        logger.info("INTEGRATION WITH CHECKPOINTING")
        logger.info("=" * 70)
        logger.info(f"Checkpoint interval: {checkpoint_interval/(2*np.pi):.0f} years")
        
        # Create output directory
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint_dir = output_path.parent / 'checkpoints'
        checkpoint_dir.mkdir(exist_ok=True)
        
        # Initialize archive
        self.sim.save_to_file(output_file, interval=pencatatan, delete_file=True)
        
        # Calculate checkpoints
        direction = 1 if t_final > 0 else -1
        n_checkpoints = int(abs(t_final) / checkpoint_interval)
        
        import time
        start_time = time.time()
        
        logger.info(f"Number of checkpoints: {n_checkpoints}")
        
        with tqdm(total=n_checkpoints, desc="Checkpoints", unit="checkpoint") as pbar:
            for i in range(n_checkpoints):
                t_checkpoint = direction * (i + 1) * checkpoint_interval
                
                try:
                    self.sim.integrate(t_checkpoint, exact_finish_time=0)
                    
                    # Save checkpoint
                    checkpoint_file = checkpoint_dir / f"checkpoint_{i:04d}.bin"
                    self.sim.save(str(checkpoint_file))
                    
                    # Update progress
                    errors = self.get_conservation_errors()
                    pbar.update(1)
                    pbar.set_postfix({
                        't_years': f"{self.sim.t/(2*np.pi):.0f}",
                        'E_err': f"{errors['energy_error']:.2e}"
                    })
                    
                except Exception as e:
                    logger.error(f"Integration failed at checkpoint {i}: {e}")
                    raise
        
        # Final integration to exact t_final
        if abs(self.sim.t) < abs(t_final):
            self.sim.integrate(t_final, exact_finish_time=0)
        
        end_time = time.time()
        runtime = end_time - start_time
        
        errors = self.get_conservation_errors()
        
        logger.info("=" * 70)
        logger.info("INTEGRATION COMPLETE")
        logger.info("=" * 70)
        logger.info(f"Runtime: {runtime/3600:.2f} hours")
        logger.info(f"Energy error: {errors['energy_error']:.2e}")
        
        return {
            'energy_error': errors['energy_error'],
            'ang_mom_error': errors['ang_mom_error'],
            'n_particles': self.sim.N,
            'runtime': runtime,
            'final_time': self.sim.t
        }
    
    def resume_from_checkpoint(self, checkpoint_file: str) -> None:
        """
        Resume integration from a saved checkpoint.
        
        Parameters
        ----------
        checkpoint_file : str
            Path to checkpoint file
        """
        logger.info(f"Resuming from checkpoint: {checkpoint_file}")
        
        try:
            self.sim = rebound.Simulation.from_file(checkpoint_file)
            
            # Restore initial values (these should be saved separately in production)
            if self.initial_energy is None:
                logger.warning("Initial energy not set. Conservation errors may be incorrect.")
            
            logger.info(f"Simulation resumed at t = {self.sim.t/(2*np.pi):.0f} years")
            logger.info(f"Number of particles: {self.sim.N}")
            
        except Exception as e:
            logger.error(f"Failed to resume from checkpoint: {e}")
            raise
