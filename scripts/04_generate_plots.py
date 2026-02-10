import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pickle
from tqdm import tqdm

from src.analysis import OrbitAnalyzer
from src.visualization import (
    plot_general_orbit_context,
    plot_corotating_frame,
    plot_orbital_evolution_with_sigma,
    plot_relative_dynamics,
    plot_namouni_phase_portrait,
    plot_orbital_elements_evolution
)
import matplotlib.pyplot as plt


def plot_zoomed_transition(time, lambda_r, a, t_start, t_end, output_file):
    from src.visualization import setup_plot_style
    setup_plot_style()
    
    mask = (time >= t_start) & (time <= t_end)
    
    if not np.any(mask):
        print(f"  ⚠ No data in range {t_start} to {t_end}")
        return
    
    t_slice = time[mask]
    lambda_r_slice = np.degrees(lambda_r[mask])
    a_slice = a[mask]
    
    fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    ax[0].plot(t_slice / 1e3, lambda_r_slice, 'k-', linewidth=1.5, alpha=0.8)
    ax[0].axhline(0, color='blue', linestyle='--', alpha=0.6, linewidth=1.5, label='QS Center (0°)')
    ax[0].axhline(180, color='green', linestyle='--', alpha=0.6, linewidth=1.5, label='HS Center (±180°)')
    ax[0].axhline(-180, color='green', linestyle='--', alpha=0.6, linewidth=1.5)
    ax[0].fill_between(t_slice / 1e3, -60, 60, alpha=0.1, color='blue', label='Domain I')
    ax[0].fill_between(t_slice / 1e3, 120, 180, alpha=0.1, color='green', label='Domain III')
    ax[0].fill_between(t_slice / 1e3, -180, -120, alpha=0.1, color='green')
    ax[0].set_ylabel(r'Resonant Angle $\lambda_r$ (°)', fontsize=12)
    ax[0].set_ylim([-200, 200])
    ax[0].grid(True, alpha=0.3)
    ax[0].legend(fontsize=9, loc='upper right')
    ax[0].set_title(f'Detailed Transition View ({t_start/1e3:.1f} to {t_end/1e3:.1f} kyr)', 
                   fontsize=13, fontweight='bold')
    
    ax[1].plot(t_slice / 1e3, a_slice, 'k-', linewidth=1.5, alpha=0.8)
    earth_a = 1.0
    ax[1].axhline(earth_a, color='blue', linestyle=':', alpha=0.5, linewidth=1.0, label='Earth\'s orbit')
    ax[1].set_ylabel('Semi-major Axis (AU)', fontsize=12)
    ax[1].set_xlabel('Time (kyr)', fontsize=12)
    ax[1].grid(True, alpha=0.3)
    ax[1].legend(fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved zoomed plot: {output_file}")
    plt.close(fig)


def main():
    print("=" * 80)
    print("2025 PN7 VISUALIZATION PIPELINE")
    print("=" * 80)
    
    figures_dir = Path('figures')
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    results_dir = Path('data/results')
    
    print("\n[1/6] Loading data...")
    
    with open(results_dir / 'asteroid_data.pkl', 'rb') as f:
        asteroid_data = pickle.load(f)
    
    with open(results_dir / 'earth_data.pkl', 'rb') as f:
        earth_data = pickle.load(f)
    
    with open(results_dir / 'derived_params.pkl', 'rb') as f:
        derived_params = pickle.load(f)
    
    try:
        with open(results_dir / 'full_analysis.pkl', 'rb') as f:
            analysis_results = pickle.load(f)
    except FileNotFoundError:
        print("  Warning: full_analysis.pkl not found, skipping some plots")
        analysis_results = None
    
    print("  ✓ Data loaded")
    
    time = asteroid_data['time']
    
    print("\n[2/6] Generating Fig 1: Orbit Context & Tisserand...")
    fig1 = plot_general_orbit_context(
        asteroid_data['x_nominal'],
        asteroid_data['y_nominal'],
        asteroid_data['z_nominal'],
        time,
        derived_params['T_earth_nominal'],
        earth_data['x'],
        earth_data['y'],
        output_file=str(figures_dir / 'fig01_orbit_context.png')
    )
    print("  ✓ Saved fig01_orbit_context.png")
    
    print("\n[3/6] Generating Fig 2: Co-rotating Frame...")
    coorbital_mask = np.abs(derived_params['delta_a_nominal']) < 0.03
    fig2 = plot_corotating_frame(
        derived_params['x_rot_nominal'],
        derived_params['y_rot_nominal'],
        time,
        coorbital_mask=coorbital_mask,
        output_file=str(figures_dir / 'fig02_corotating_frame.png')
    )
    print("  ✓ Saved fig02_corotating_frame.png")
    
    print("\n[4/6] Generating Fig 3: Orbital Evolution (Spaghetti Plot for Clones)...")
    # Combine data for spaghetti plot - need raw clone trajectories
    combined_data_for_fig3 = {
        'a_nominal': asteroid_data['a_nominal'],
        'a_clones': asteroid_data['a_clones'],
        'e_nominal': asteroid_data['e_nominal'],
        'e_clones': asteroid_data['e_clones'],
        'inc_nominal': asteroid_data['inc_nominal'],
        'inc_clones': asteroid_data['inc_clones']
    }
    
    fig3 = plot_orbital_evolution_with_sigma(
        time,
        combined_data_for_fig3,
        output_file=str(figures_dir / 'fig03_orbital_evolution.png')
    )
    print("  ✓ Saved fig03_orbital_evolution.png (individual clone trajectories)")
    
    print("\n[5/6] Generating Fig 4: Relative Dynamics...")
    fig4 = plot_relative_dynamics(
        time,
        derived_params['lambda_r_nominal'],
        delta_a=derived_params['delta_a_nominal'],
        lambda_r_std=derived_params['lambda_r_std'],
        output_file=str(figures_dir / 'fig04_relative_dynamics.png')
    )
    print("  ✓ Saved fig04_relative_dynamics.png")
    
    print("\n[6/6] Generating Fig 5: Namouni Phase Portrait...")
    fig5 = plot_namouni_phase_portrait(
        derived_params['e_r_nominal'],
        derived_params['omega_r_nominal'],
        time,
        coorbital_mask=coorbital_mask,
        output_file=str(figures_dir / 'fig05_phase_portrait.png')
    )
    print("  ✓ Saved fig05_phase_portrait.png")
    
    print("\n[BONUS] Generating complete orbital evolution plot...")
    fig_bonus = plot_orbital_elements_evolution(
        time,
        asteroid_data['a_nominal'],
        asteroid_data['e_nominal'],
        asteroid_data['inc_nominal'],
        asteroid_data['omega_nominal'],
        asteroid_data['Omega_nominal'],
        asteroid_data['M_nominal'],
        output_file=str(figures_dir / 'fig_bonus_full_elements.png')
    )
    print("  ✓ Saved fig_bonus_full_elements.png")
    
    # --- TAMBAHAN: ZOOM PLOTS untuk Detail Transisi ---
    print("\n[EXTRA] Generating zoomed transition plots...")
    print("  (Mencari transisi dari summary.txt...)")
    
    # Baca summary.txt untuk cari transisi
    summary_file = results_dir / 'summary.txt'
    if summary_file.exists():
        with open(summary_file, 'r') as f:
            summary_text = f.read()
        
        # Cari mention "transition" di summary
        if 'transition' in summary_text.lower():
            print("  ✓ Found transition mentions in summary")
            
            # Contoh: Plot beberapa window zoom
            # Window 1: Transisi backward (cari di time negatif)
            backward_time = time[time < 0]
            if len(backward_time) > 0:
                # Ambil window di tengah-tengah backward integration
                mid_back = len(backward_time) // 2
                t_center = time[mid_back]
                window = 10000  # 10 kyr window
                
                plot_zoomed_transition(
                    time,
                    derived_params['lambda_r_nominal'],
                    asteroid_data['a_nominal'],
                    t_center - window,
                    t_center + window,
                    str(figures_dir / 'fig_zoom_backward.png')
                )
            
            # Window 2: Transisi forward (cari di time positif)
            forward_time = time[time > 0]
            if len(forward_time) > 0:
                mid_fwd = len(time) - len(forward_time) // 2
                t_center = time[mid_fwd]
                window = 10000  # 10 kyr window
                
                plot_zoomed_transition(
                    time,
                    derived_params['lambda_r_nominal'],
                    asteroid_data['a_nominal'],
                    t_center - window,
                    t_center + window,
                    str(figures_dir / 'fig_zoom_forward.png')
                )
            
            # Window 3: Sekitar present day (±5000 years)
            plot_zoomed_transition(
                time,
                derived_params['lambda_r_nominal'],
                asteroid_data['a_nominal'],
                -5000,
                5000,
                str(figures_dir / 'fig_zoom_present.png')
            )
            
            print("  ✓ Zoomed plots generated (check figures/ folder)")
        else:
            print("  ⚠ No obvious transitions found in summary, skipping zoom plots")
    else:
        print("  ⚠ summary.txt not found, skipping zoom plots")
    
    print("\n" + "=" * 80)
    print("✅ ALL PLOTS GENERATED SUCCESSFULLY!")
    print(f"   Output directory: {figures_dir.absolute()}")
    print("   💡 Tip: Lihat fig05_phase_portrait.png untuk melihat Domain I/II/III")
    print("   💡 Tip: Lihat fig_zoom_*.png untuk detail transisi seperti di paper")
    print("=" * 80)


if __name__ == '__main__':
    main()
