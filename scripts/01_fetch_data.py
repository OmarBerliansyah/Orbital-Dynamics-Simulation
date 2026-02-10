import sys
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from horizon_fetch import fetch_all_initial_conditions
from utils import load_config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('fetch_data.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description='Fetch initial conditions from JPL HORIZONS for 2025 PN7 simulation'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/simulation_config.yaml',
        help='Path to configuration file (default: config/simulation_config.yaml)'
    )
    
    parser.add_argument(
        '--epoch',
        type=float,
        default=None,
        help='Epoch as Julian Date (default: from config file)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='data/raw/initial_conditions.pkl',
        help='Output file path (default: data/raw/initial_conditions.pkl)'
    )
    
    args = parser.parse_args()
    
    logger.info("")
    logger.info("=" * 70)
    logger.info("2025 PN7 ORBITAL DYNAMICS SIMULATION")
    logger.info("Initial Conditions Fetching Script")
    logger.info("=" * 70)
    logger.info("")
    
    try:
        logger.info(f"Loading configuration from {args.config}")
        config = load_config(args.config)
        
        if args.epoch is not None:
            epoch_jd = args.epoch
            logger.info(f"Using epoch from command line: JD {epoch_jd}")
        else:
            epoch_jd = config['INITIAL_CONDITIONS']['epoch_jd']
            logger.info(f"Using epoch from config: JD {epoch_jd}")
            logger.info(f"Calendar date: {config['INITIAL_CONDITIONS']['epoch_calendar']}")
        
        logger.info(f"Output file: {args.output}")
        logger.info("")
        
        data = fetch_all_initial_conditions(
            epoch_jd=epoch_jd,
            config_path=args.config,
            output_file=args.output
        )
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("SUMMARY")
        logger.info("=" * 70)
        
        n_planets = sum(1 for k, v in data.items() 
                       if isinstance(v, dict) and 'x' in v)
        
        logger.info(f"Epoch: JD {data['epoch_jd']}")
        logger.info(f"Calendar: {data['epoch_iso']}")
        logger.info(f"Reference frame: {data['reference_frame']}")
        logger.info(f"Bodies with state vectors: {n_planets}")
        
        if 'asteroid_elements' in data:
            ast = data['asteroid_elements']
            logger.info(f"\nAsteroid: {ast['name']}")
            logger.info(f"  a = {ast['a']:.9f} AU")
            logger.info(f"  e = {ast['e']:.7f}")
            logger.info(f"  i = {ast['inc']:.6f}°")
            logger.info(f"  Ω = {ast['Omega']:.6f}°")
            logger.info(f"  ω = {ast['omega']:.6f}°")
            logger.info(f"  M = {ast['M']:.6f}°")
        
        logger.info("")
        logger.info("✅ Initial conditions fetched successfully!")
        logger.info("")
        logger.info("Next steps:")
        logger.info("1. Review the data in: " + args.output)
        logger.info("2. Run test integration: python scripts/02_run_integration.py --test")
        logger.info("3. Run full integration: python scripts/02_run_integration.py --direction both")
        logger.info("")
    
    except Exception as e:
        logger.error("")
        logger.error("=" * 70)
        logger.error("ERROR")
        logger.error("=" * 70)
        logger.error(f"Failed to fetch initial conditions: {e}")
        logger.error("")
        logger.error("Possible solutions:")
        logger.error("1. Check internet connection (JPL HORIZONS requires internet)")
        logger.error("2. Verify epoch date is valid")
        logger.error("3. Check that config file exists and is valid")
        logger.error("4. See fetch_data.log for detailed error messages")
        logger.error("")
        sys.exit(1)


if __name__ == '__main__':
    main()
