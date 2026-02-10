import sys
from pathlib import Path
import logging

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analysis import OrbitAnalyzer, TransitionDetector

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    print("=" * 80)
    print("2025 PN7 ANALYSIS PIPELINE")
    print("=" * 80)
    
    data_dir = Path('data/processed')
    results_dir = Path('data/results')
    
    archive_fwd = data_dir / 'simulation_forward.bin'
    archive_bwd = data_dir / 'simulation_backward.bin'
    
    if not archive_fwd.exists() or not archive_bwd.exists():
        logger.error("Simulation archives not found!")
        logger.error(f"Looking for: {archive_fwd}")
        logger.error(f"Looking for: {archive_bwd}")
        logger.error("Please run 02_run_integration.py first.")
        sys.exit(1)
        
    print(f"\n[1/4] Initializing OrbitAnalyzer...")
    print(f"      Forward archive: {archive_fwd}")
    print(f"      Backward archive: {archive_bwd}")
    
    analyzer = OrbitAnalyzer(str(archive_fwd), str(archive_bwd), n_clones=10)
    
    print("\n[2/4] Extracting orbital elements (Nominal + Clones)...")
    asteroid_data = analyzer.extract_orbital_elements_with_clones('2025PN7')
    print("      ✓ Asteroid data extracted")
    
    print("\n[3/4] Extracting Earth data...")
    earth_data = analyzer.extract_earth_elements()
    print("      ✓ Earth data extracted")
    
    print("\n[4/4] Calculating derived parameters & statistics...")
    derived_params = analyzer.calculate_derived_parameters_with_clones(asteroid_data, earth_data)
    
    print(f"\nSaving results to {results_dir}...")
    analyzer.save_extracted_data(asteroid_data, earth_data, derived_params, str(results_dir))
    
    print("\n[5/5] Generating summary report...")
    detector = TransitionDetector(asteroid_data, earth_data, derived_params, n_clones=10)
    detector.save_all_results(str(results_dir))
    print("      ✓ Summary report saved")
    
    print("\n" + "=" * 80)
    print("✅ ANALYSIS COMPLETE!")
    print("   Now you can run: python scripts/04_generate_plots.py")
    print("=" * 80)

if __name__ == '__main__':
    main()
