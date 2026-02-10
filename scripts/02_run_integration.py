import sys
import argparse
import logging
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from integration import OrbitalSimulation

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('integration.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def run_test_integration(config_path: str = 'config/simulation_config.yaml'):
    logger.info("=" * 70)
    logger.info("TEST INTEGRATION MODE")
    logger.info("=" * 70)
    
    sim = OrbitalSimulation(config_path)
    sim.add_particles_from_horizons('data/raw/initial_conditions.pkl')
    sim.setup_integrator()
    
    t_test = 2 * np.pi * 1000
    pencatatan = 2 * np.pi * 10
    
    logger.info("Running test integration (1000 years)...")
    
    stats = sim.integrate_forward(
        t_final=t_test,
        pencatatan=pencatatan,
        output_file='data/processed/test_integration.bin'
    )
    
    logger.info("=" * 70)
    logger.info("TEST INTEGRATION RESULTS")
    logger.info("=" * 70)
    logger.info(f"Energy error: {stats['energy_error']:.2e}")
    logger.info(f"Angular momentum error: {stats['ang_mom_error']:.2e}")
    logger.info(f"Number of particles: {stats['n_particles']}")
    logger.info(f"Runtime: {stats['runtime']:.2f} seconds")
    
    if stats['energy_error'] < 1e-10:
        logger.info("Energy conservation: OK")
    else:
        logger.warning("Energy conservation: Error (too large)")
    
    if stats['ang_mom_error'] < 1e-10:
        logger.info("Angular momentum conservation: OK")
    else:
        logger.warning("Angular momentum conservation: Error (too large)")
    
    logger.info("Test integration complete!")


def run_forward_integration(config_path: str = 'config/simulation_config.yaml',
                           use_checkpoints: bool = False):
    logger.info("=" * 70)
    logger.info("FORWARD INTEGRATION: 0 → +1,000,000 years")
    logger.info("=" * 70)
    
    sim = OrbitalSimulation(config_path)
    
    logger.info("Loading initial conditions...")
    sim.add_particles_from_horizons('data/raw/initial_conditions.pkl')
    sim.setup_integrator()
    
    if use_checkpoints:
        logger.info("Using checkpoint-based integration...")
        stats = sim.integrate_with_monitoring(
            t_final=sim.config['SIMULATION_PARAMETERS']['t_forward'],
            pencatatan=sim.config['SIMULATION_PARAMETERS']['pencatatan'],
            output_file='data/processed/sim_forward.bin',
            checkpoint_interval=2*np.pi*1e5  # 100k years
        )
    else:
        stats = sim.integrate_forward()
    
    logger.info("=" * 70)
    logger.info("FORWARD INTEGRATION COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Total runtime: {stats['runtime']/3600:.2f} hours")
    logger.info(f"Final energy error: {stats['energy_error']:.2e}")
    logger.info(f"Final angular momentum error: {stats['ang_mom_error']:.2e}")


def run_backward_integration(config_path: str = 'config/simulation_config.yaml',
                             use_checkpoints: bool = False):
    logger.info("=" * 70)
    use_checkpoints : bool
    logger.info("=" * 70)
    logger.info("BACKWARD INTEGRATION: 0 → -1,000,000 years")
    logger.info("=" * 70)
    
    # Initialize simulation (fresh instance)
    sim = OrbitalSimulation(config_path)
    
    # Add particles
    logger.info("Loading initial conditions...")
    sim.add_particles_from_horizons('data/raw/initial_conditions.pkl')
    
    # Setup integrator
    sim.setup_integrator()
    
    # Run integration
    if use_checkpoints:
        logger.info("Using checkpoint-based integration...")
        stats = sim.integrate_with_monitoring(
            t_final=sim.config['SIMULATION_PARAMETERS']['t_backward'],
            pencatatan=-abs(sim.config['SIMULATION_PARAMETERS']['pencatatan']),
            output_file='data/processed/sim_backward.bin',
            checkpoint_interval=-2*np.pi*1e5  # -100k years
        )
    else:
        stats = sim.integrate_backward()
    
    logger.info("=" * 70)
    logger.info("BACKWARD INTEGRATION COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Total runtime: {stats['runtime']/3600:.2f} hours")
    logger.info(f"Final energy error: {stats['energy_error']:.2e}")
    logger.info(f"Final angular momentum error: {stats['ang_mom_error']:.2e}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Run orbital integration for 2025 PN7 simulation'
    )
    
    parser.add_argument(
        '--direction',
        type=str,
        choices=['forward', 'backward', 'both'],
        default='both',
        help='Integration direction (default: both)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/simulation_config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--test',
        action='store_true',
        help='Run short test integration (1000 years) instead of full run'
    )
    
    parser.add_argument(
        '--checkpoints',
        action='store_true',
        help='Use checkpoint-based integration (recommended for long runs)'
    )
    
    args = parser.parse_args()
    
    # Print header
    logger.info("")
    logger.info("=" * 70)
    logger.info("2025 PN7 ORBITAL DYNAMICS SIMULATION")
    logger.info("Integration Runner Script")
    logger.info("=" * 70)
    logger.info("")
    
    try:
        if args.test:
            # Run test integration
            run_test_integration(args.config)
        
        elif args.direction == 'forward':
            # Forward integration only
            run_forward_integration(args.config, args.checkpoints)
        
        elif args.direction == 'backward':
            # Backward integration only
            run_backward_integration(args.config, args.checkpoints)
        
        else:  # both
            # Run both integrations
            logger.info("Running both forward and backward integrations...")
            logger.info("")
            
            run_forward_integration(args.config, args.checkpoints)
            
            logger.info("")
            logger.info("=" * 70)
            logger.info("Starting backward integration...")
            logger.info("=" * 70)
            logger.info("")
            
            run_backward_integration(args.config, args.checkpoints)
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("ALL INTEGRATIONS COMPLETE!")
        logger.info("=" * 70)
        logger.info("")
        logger.info("Next steps:")
        logger.info("1. Run: python scripts/03_analyze_results.py")
        logger.info("2. Run: python scripts/04_generate_plots.py")
        logger.info("")
    
    except Exception as e:
        logger.error(f"Integration failed with error: {e}")
        logger.error("Check integration.log for details")
        sys.exit(1)


if __name__ == '__main__':
    main()
