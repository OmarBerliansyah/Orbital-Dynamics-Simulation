import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from typing import Dict, Optional, Tuple


COLORS = {
    'sun': '#FDB813',
    'earth': '#6B93D6',
    'asteroid': '#E74C3C',
    'nominal': '#2E86AB',
    'venus': '#FFC649',
    'mars': '#C1440E',
    'jupiter': '#C88B3A',
    'uncertainty': '#B3D9FF',
    'mean': '#0066CC'
}


def setup_plot_style():
    mpl.rcParams['figure.dpi'] = 300
    mpl.rcParams['savefig.dpi'] = 300
    mpl.rcParams['font.size'] = 10
    mpl.rcParams['font.family'] = 'serif'
    mpl.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    mpl.rcParams['axes.labelsize'] = 11
    mpl.rcParams['axes.titlesize'] = 12
    mpl.rcParams['xtick.labelsize'] = 9
    mpl.rcParams['ytick.labelsize'] = 9
    mpl.rcParams['legend.fontsize'] = 9
    mpl.rcParams['lines.linewidth'] = 1.0
    mpl.rcParams['lines.markersize'] = 1.0
    mpl.rcParams['grid.alpha'] = 0.3
    mpl.rcParams['grid.linestyle'] = '--'
    mpl.rcParams['savefig.bbox'] = 'tight'
    mpl.rcParams['savefig.pad_inches'] = 0.05


def plot_general_orbit_context(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                               time: np.ndarray, tisserand_earth: np.ndarray,
                               earth_x: np.ndarray, earth_y: np.ndarray,
                               output_file: Optional[str] = None) -> Figure:
    setup_plot_style()
    
    MAX_POINTS = 10000
    step = max(1, len(time) // MAX_POINTS)
    
    fig = plt.figure(figsize=(14, 6))
    
    ax1 = fig.add_subplot(121, projection='3d')
    
    ax1.plot(x[::step], y[::step], z[::step], '-', color=COLORS['asteroid'], 
             linewidth=0.5, alpha=0.6, label='2025 PN7')
    
    ax1.plot(earth_x[::step], earth_y[::step], np.zeros_like(earth_x[::step]), '-', 
             color=COLORS['earth'], linewidth=0.8, alpha=0.4, label='Earth orbit')
    
    ax1.scatter([0], [0], [0], color=COLORS['sun'], s=200, marker='*', 
                edgecolors='orange', linewidths=1.5, label='Sun', zorder=10)
    
    ax1.set_xlabel('X (AU)', fontsize=10)
    ax1.set_ylabel('Y (AU)', fontsize=10)
    ax1.set_zlabel('Z (AU)', fontsize=10)
    ax1.set_title('Heliocentric Orbit', fontsize=12, pad=10)
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, alpha=0.2)
    
    max_range = 1.5
    ax1.set_xlim([-max_range, max_range])
    ax1.set_ylim([-max_range, max_range])
    ax1.set_zlim([-0.5, 0.5])
    
    ax2 = fig.add_subplot(122)
    
    ax2.plot(time[::step] / 1e3, tisserand_earth[::step], '-', color=COLORS['nominal'], 
             linewidth=1.0, label='$T_\\oplus$')
    ax2.axhline(y=3.0, color='red', linestyle='--', linewidth=1.0, 
                alpha=0.6, label='$T = 3.0$')
    
    ax2.set_xlabel('Time (kyr)', fontsize=11)
    ax2.set_ylabel('Tisserand Parameter ($T_\\oplus$)', fontsize=11)
    ax2.set_title('Tisserand Parameter Evolution', fontsize=12)
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_file:
        fig.savefig(output_file, dpi=300, bbox_inches='tight')
    
    return fig


def plot_corotating_frame(x_rot: np.ndarray, y_rot: np.ndarray, time: np.ndarray,
                          coorbital_mask: Optional[np.ndarray] = None,
                          output_file: Optional[str] = None) -> Figure:
    """
    Fig 2: Sun-Earth co-rotating frame trajectory.
    
    Parameters
    ----------
    x_rot, y_rot : np.ndarray
        Co-rotating frame coordinates (AU)
    time : np.ndarray
        Time array (years)
    coorbital_mask : np.ndarray, optional
        Boolean mask for co-orbital periods
    output_file : str, optional
        Output filename
    
    Returns
    -------
    fig : plt.Figure
    """
    setup_plot_style()
    
    # Smart sampling (max 20k points)
    MAX_POINTS = 20000
    step = max(1, len(time) // MAX_POINTS)
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    if coorbital_mask is not None:
        mask_sampled = coorbital_mask[::step]
        x_plot = x_rot[::step][mask_sampled]
        y_plot = y_rot[::step][mask_sampled]
        time_plot = time[::step][mask_sampled]
    else:
        x_plot = x_rot[::step]
        y_plot = y_rot[::step]
        time_plot = time[::step]
    
    scatter = ax.scatter(x_plot, y_plot, c=time_plot / 1e3, cmap='viridis', 
                        s=0.5, alpha=0.6, rasterized=True)
    
    ax.scatter([0], [0], color=COLORS['earth'], s=300, marker='o', 
              edgecolors='darkblue', linewidths=2, label='Earth', zorder=10)
    
    # Hill sphere
    r_hill = 0.01
    hill_sphere = Circle((0, 0), r_hill, fill=False, edgecolor=COLORS['earth'], 
                         linestyle='--', linewidth=1.5, alpha=0.5, label='Hill sphere')
    ax.add_patch(hill_sphere)
    
    # Lagrange points L3, L4, L5
    ax.plot([-1.0], [0], 'ko', markersize=8, alpha=0.6, label='$L_3$')
    ax.plot([0.5], [0.866], '^', color='green', markersize=10, alpha=0.7, label='$L_4$')
    ax.plot([0.5], [-0.866], 'v', color='green', markersize=10, alpha=0.7, label='$L_5$')
    
    ax.set_xlabel('$x_{rot}$ (AU)', fontsize=11)
    ax.set_ylabel('$y_{rot}$ (AU)', fontsize=11)
    ax.set_title('Sun-Earth Co-rotating Frame', fontsize=12)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)
    
    cbar = plt.colorbar(scatter, ax=ax, label='Time (kyr)')
    cbar.ax.tick_params(labelsize=9)
    
    ax.set_xlim([-1.2, 1.2])
    ax.set_ylim([-1.2, 1.2])
    
    plt.tight_layout()
    
    if output_file:
        fig.savefig(output_file, dpi=300, bbox_inches='tight')
    
    return fig


def plot_orbital_evolution_with_sigma(time: np.ndarray, data: Dict,
                                      output_file: Optional[str] = None) -> Figure:
    """
    Fig 3: Orbital element evolution with individual clone trajectories (Spaghetti Plot).
    
    This visualization style is more appropriate for chaotic orbital systems where
    some clones may escape or have very different evolution. Shows the diversity
    of possible trajectories instead of misleading mean±std for multimodal distributions.
    
    Parameters
    ----------
    time : np.ndarray
        Time array (years)
    data : dict
        Dictionary containing orbital elements with keys:
        'a_nominal', 'a_clones', 'e_nominal', 'e_clones', 'inc_nominal', 'inc_clones'
    output_file : str, optional
        Output filename
    
    Returns
    -------
    fig : plt.Figure
    """
    setup_plot_style()
    
    # Smart sampling (max 20k points)
    MAX_POINTS = 20000
    step = max(1, len(time) // MAX_POINTS)
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    time_kyr = time[::step] / 1e3
    
    # Check if clone data available
    has_clones = 'a_clones' in data and data['a_clones'] is not None
    
    # --- PANEL 1: Semi-major Axis ---
    if has_clones:
        n_clones = data['a_clones'].shape[0]
        # Plot individual clones (spaghetti)
        for i in range(n_clones):
            axes[0].plot(time_kyr, data['a_clones'][i, ::step], '-', 
                        color='lightgray', alpha=0.4, linewidth=0.6, zorder=1)
        
        # Add 25-75 percentile band for reference
        a_p25 = np.percentile(data['a_clones'][:, ::step], 25, axis=0)
        a_p75 = np.percentile(data['a_clones'][:, ::step], 75, axis=0)
        axes[0].fill_between(time_kyr, a_p25, a_p75,
                            alpha=0.2, color='blue', label='25-75%ile (bulk)', zorder=2)
    
    # Plot Nominal trajectory (thick, prominent)
    axes[0].plot(time_kyr, data['a_nominal'][::step], '-', linewidth=2.0, 
                color='black', label='Nominal', zorder=10)
    
    # Reference lines
    axes[0].axhline(y=1.0, color='blue', linestyle='--', 
                   linewidth=1.2, alpha=0.6, label='Earth orbit', zorder=5)
    
    axes[0].set_ylabel('$a$ (AU)', fontsize=12)
    axes[0].set_ylim([0.5, 1.8])  # Focus on main population near Earth
    axes[0].legend(loc='upper right', fontsize=10, framealpha=0.9)
    axes[0].grid(True, alpha=0.3, linestyle=':')
    axes[0].set_title('Orbital Evolution: Individual Clone Trajectories (Chaotic System)', 
                     fontsize=13, fontweight='bold', pad=10)
    
    # --- PANEL 2: Eccentricity ---
    if has_clones:
        for i in range(n_clones):
            axes[1].plot(time_kyr, data['e_clones'][i, ::step], '-', 
                        color='lightgray', alpha=0.4, linewidth=0.6, zorder=1)
        
        e_p25 = np.percentile(data['e_clones'][:, ::step], 25, axis=0)
        e_p75 = np.percentile(data['e_clones'][:, ::step], 75, axis=0)
        axes[1].fill_between(time_kyr, e_p25, e_p75,
                            alpha=0.2, color='blue', zorder=2)
    
    axes[1].plot(time_kyr, data['e_nominal'][::step], '-', linewidth=2.0,
                color='black', zorder=10)
    
    # NEA classification reference
    axes[1].axhline(y=0, color='gray', linewidth=0.8, alpha=0.4)
    axes[1].text(time_kyr[-1]*0.02, 0.52, 'Apollo/Amor boundary varies with $a$', 
                fontsize=8, style='italic', alpha=0.6)
    
    axes[1].set_ylabel('$e$', fontsize=12)
    axes[1].set_ylim([0, 0.6])  # Cap to show relevant range
    axes[1].grid(True, alpha=0.3, linestyle=':')
    
    # --- PANEL 3: Inclination ---
    if has_clones:
        for i in range(n_clones):
            inc_clone_deg = np.degrees(data['inc_clones'][i, ::step])
            axes[2].plot(time_kyr, inc_clone_deg, '-', 
                        color='lightgray', alpha=0.4, linewidth=0.6, zorder=1)
        
        inc_p25 = np.degrees(np.percentile(data['inc_clones'][:, ::step], 25, axis=0))
        inc_p75 = np.degrees(np.percentile(data['inc_clones'][:, ::step], 75, axis=0))
        axes[2].fill_between(time_kyr, inc_p25, inc_p75,
                            alpha=0.2, color='blue', zorder=2)
    
    inc_nominal_deg = np.degrees(data['inc_nominal'][::step])
    axes[2].plot(time_kyr, inc_nominal_deg, '-', linewidth=2.0,
                color='black', zorder=10)
    
    axes[2].set_ylabel('$i$ (°)', fontsize=12)
    axes[2].set_xlabel('Time (kyr)', fontsize=12)
    axes[2].set_ylim([0, max(30, np.percentile(inc_nominal_deg, 99)*1.1)])  # Dynamic limit
    axes[2].grid(True, alpha=0.3, linestyle=':')
    
    # Add text annotation about chaotic nature
    if has_clones:
        fig.text(0.99, 0.01, 
                f'Note: Gray lines = individual clones (n={n_clones}). '
                'Some trajectories show divergence indicating chaotic dynamics.',
                ha='right', va='bottom', fontsize=8, style='italic', alpha=0.7)
    
    plt.tight_layout()
    
    if output_file:
        fig.savefig(output_file, dpi=300, bbox_inches='tight')
    
    return fig


def plot_relative_dynamics(time: np.ndarray, lambda_r: np.ndarray,
                           delta_a: Optional[np.ndarray] = None,
                           lambda_r_std: Optional[np.ndarray] = None,
                           output_file: Optional[str] = None) -> Figure:
    """
    Fig 4: Relative mean longitude and semi-major axis.
    
    Parameters
    ----------
    time : np.ndarray
        Time array (years)
    lambda_r : np.ndarray
        Relative mean longitude (radians)
    delta_a : np.ndarray, optional
        Relative semi-major axis (AU)
    lambda_r_std : np.ndarray, optional
        Standard deviation of lambda_r across clones
    output_file : str, optional
        Output filename
    
    Returns
    -------
    fig : plt.Figure
    """
    setup_plot_style()
    
    # Smart sampling (max 20k points)
    MAX_POINTS = 20000
    step = max(1, len(time) // MAX_POINTS)
    
    if delta_a is not None:
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    else:
        fig, ax = plt.subplots(figsize=(14, 6))
        axes = [ax]
    
    time_kyr = time[::step] / 1e3
    lambda_r_deg = np.degrees(lambda_r[::step])
    
    if lambda_r_std is not None:
        lambda_r_std_deg = np.degrees(lambda_r_std[::step])
        axes[0].fill_between(time_kyr,
                            lambda_r_deg - lambda_r_std_deg,
                            lambda_r_deg + lambda_r_std_deg,
                            alpha=0.3, color=COLORS['uncertainty'], label='±1σ')
    
    axes[0].plot(time_kyr, lambda_r_deg, '-', color=COLORS['nominal'], 
                linewidth=0.8, label='$\\lambda_r$')
    axes[0].axhline(y=0, color='gray', linestyle='--', linewidth=1.0, alpha=0.5)
    axes[0].axhline(y=180, color='gray', linestyle='--', linewidth=1.0, alpha=0.5)
    axes[0].axhline(y=-180, color='gray', linestyle='--', linewidth=1.0, alpha=0.5)
    axes[0].set_ylabel('$\\lambda_r$ (°)', fontsize=11)
    axes[0].set_title('Co-orbital Dynamics: Relative Mean Longitude', fontsize=12)
    axes[0].legend(loc='upper right', fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([-200, 200])
    
    if delta_a is not None:
        delta_a_sampled = delta_a[::step]
        axes[1].plot(time_kyr, delta_a_sampled, '-', color=COLORS['mars'], linewidth=0.8)
        axes[1].axhline(y=0, color='gray', linestyle='--', linewidth=1.0, alpha=0.5)
        axes[1].axhline(y=0.03, color='red', linestyle='--', linewidth=1.0, 
                       alpha=0.5, label='Co-orbital threshold')
        axes[1].axhline(y=-0.03, color='red', linestyle='--', linewidth=1.0, alpha=0.5)
        axes[1].set_ylabel('$\\Delta a$ (AU)', fontsize=11)
        axes[1].set_xlabel('Time (kyr)', fontsize=11)
        axes[1].legend(loc='upper right', fontsize=9)
        axes[1].grid(True, alpha=0.3)
    else:
        axes[0].set_xlabel('Time (kyr)', fontsize=11)
    
    plt.tight_layout()
    
    if output_file:
        fig.savefig(output_file, dpi=300, bbox_inches='tight')
    
    return fig


def plot_namouni_phase_portrait(e_r: np.ndarray, omega_r: np.ndarray, 
                                time: np.ndarray,
                                coorbital_mask: Optional[np.ndarray] = None,
                                output_file: Optional[str] = None) -> Figure:
    """
    Fig 5: Namouni Phase Portrait dengan Label Domain I, II, III (Rezky 2020 Style).
    
    Domain classification based on Namouni (1999) - sesuai terminologi Paper:
    - Domain I: Quasi-Satellite region (|λ_r| < 60°)
    - Domain II: Passing/Transition region (60° < |λ_r| < 120°)
    - Domain III: Horseshoe region (120° < |λ_r| < 180°)
    
    Parameters
    ----------
    e_r : np.ndarray
        Relative eccentricity
    omega_r : np.ndarray
        Relative argument of perihelion (radians) - dipakai sebagai proxy λ_r
    time : np.ndarray
        Time array (years)
    coorbital_mask : np.ndarray, optional
        Boolean mask for co-orbital periods
    output_file : str, optional
        Output filename
    
    Returns
    -------
    fig : plt.Figure
    """
    setup_plot_style()
    
    # Sampling agar tidak terlalu berat tapi tetap detail
    MAX_POINTS = 15000
    step = max(1, len(time) // MAX_POINTS)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Apply mask and sampling
    if coorbital_mask is not None:
        mask_sampled = coorbital_mask[::step]
        e_r_plot = e_r[::step][mask_sampled]
        omega_r_plot = omega_r[::step][mask_sampled]
        time_plot = time[::step][mask_sampled]
    else:
        e_r_plot = e_r[::step]
        omega_r_plot = omega_r[::step]
        time_plot = time[::step]
    
    # Konversi radian ke derajat
    omega_r_deg = np.degrees(omega_r_plot)
    time_kyr = time_plot / 1e3
    
    # Plot Scatter dengan warna waktu
    scatter = ax.scatter(omega_r_deg, e_r_plot, c=time_kyr, cmap='plasma',
                        s=2.5, alpha=0.7, rasterized=True, label='Trajektori')
    
    # --- MENAMBAHKAN VISUALISASI DOMAIN (KUNCI AGAR MIRIP PAPER) ---
    
    # Batas Vertikal (Resonance Angles) - garis putus-putus untuk membagi wilayah
    ax.axvline(x=-60, color='black', linestyle=':', linewidth=1.5, alpha=0.6, zorder=5)
    ax.axvline(x=60, color='black', linestyle=':', linewidth=1.5, alpha=0.6, zorder=5)
    ax.axvline(x=120, color='black', linestyle=':', linewidth=1.5, alpha=0.6, zorder=5)
    ax.axvline(x=-120, color='black', linestyle=':', linewidth=1.5, alpha=0.6, zorder=5)
    
    # Tentukan posisi label berdasarkan data
    e_max_display = min(0.25, np.percentile(e_r_plot, 99) if len(e_r_plot) > 0 else 0.2)
    label_y_low = e_max_display * 0.12
    label_y_mid = e_max_display * 0.50
    
    # Background shading untuk visual yang lebih jelas (seperti di paper)
    ax.axvspan(-60, 60, alpha=0.06, color='blue', zorder=0)  # Domain I
    ax.axvspan(-180, -120, alpha=0.06, color='green', zorder=0)  # Domain III kiri
    ax.axvspan(120, 180, alpha=0.06, color='green', zorder=0)  # Domain III kanan
    
    # --- TAMBAHKAN TEKS LABEL BESAR "DOMAIN I, II, III" ---
    
    # Domain I: Quasi-Satellite (Tengah)
    ax.text(0, label_y_low, 'DOMAIN I\n(Quasi-Satellite)', 
            ha='center', va='center', fontsize=12, fontweight='bold', 
            color='darkblue',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                     edgecolor='darkblue', alpha=0.9, linewidth=2.0),
            zorder=10)
    
    # Domain III: Horseshoe (Kiri dan Kanan Ujung)
    ax.text(150, label_y_low, 'DOMAIN III\n(Horseshoe)', 
            ha='center', va='center', fontsize=11, fontweight='bold', 
            color='darkgreen',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                     edgecolor='darkgreen', alpha=0.9, linewidth=2.0),
            zorder=10)
    ax.text(-150, label_y_low, 'DOMAIN III\n(Horseshoe)', 
            ha='center', va='center', fontsize=11, fontweight='bold', 
            color='darkgreen',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                     edgecolor='darkgreen', alpha=0.9, linewidth=2.0),
            zorder=10)
    
    # Domain II: Passing/Transition (Antara I dan III)
    ax.text(90, label_y_mid, 'DOMAIN II\n(Passing)', 
            ha='center', va='center', fontsize=10, fontweight='bold', 
            color='dimgray', style='italic',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                     alpha=0.7, edgecolor='gray', linewidth=1.0),
            zorder=10)
    ax.text(-90, label_y_mid, 'DOMAIN II\n(Passing)', 
            ha='center', va='center', fontsize=10, fontweight='bold', 
            color='dimgray', style='italic',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                     alpha=0.7, edgecolor='gray', linewidth=1.0),
            zorder=10)
    
    # Kosmetik Grafik
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.4)
    ax.set_xlabel('Relative Longitude $\\lambda_r$ / Argument $\\omega_r$ (°)', fontsize=13)
    ax.set_ylabel('Relative Eccentricity $e_r$', fontsize=13)
    ax.set_title('Phase Space Portrait (Namouni Domains I, II, III)', 
                fontsize=15, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.25, linestyle=':', linewidth=0.8)
    ax.set_xlim([-180, 180])
    ax.set_ylim(bottom=0, top=e_max_display)
    
    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax, label='Time (kyr)', pad=0.02)
    cbar.ax.tick_params(labelsize=10)
    
    # Tambahkan footer note (opsional, untuk menjelaskan terminologi)
    fig.text(0.99, 0.01, 
            'Note: Domains follow Namouni (1999) classification. Paper Rezky (2020) style.',
            ha='right', va='bottom', fontsize=8, style='italic', alpha=0.6)
    
    plt.tight_layout()
    
    if output_file:
        fig.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved {output_file} (Rezky 2020 paper style with Domains I/II/III)")
    
    return fig


def plot_orbital_elements_evolution(time: np.ndarray, a: np.ndarray, e: np.ndarray,
                                    inc: np.ndarray, omega: np.ndarray,
                                    Omega: np.ndarray, M: np.ndarray,
                                    output_file: Optional[str] = None) -> Figure:
    """
    Complete orbital element evolution (6 panels).
    
    Parameters
    ----------
    time : np.ndarray
        Time array (years)
    a, e, inc, omega, Omega, M : np.ndarray
        Orbital elements (angles in radians)
    output_file : str, optional
        Output filename
    
    Returns
    -------
    fig : plt.Figure
    """
    setup_plot_style()
    
    fig, axes = plt.subplots(6, 1, figsize=(14, 14), sharex=True)
    
    time_kyr = time / 1e3
    
    inc_deg = np.degrees(inc)
    omega_deg = np.degrees(omega)
    Omega_deg = np.degrees(Omega)
    M_deg = np.degrees(M)
    
    axes[0].plot(time_kyr, a, '-', color=COLORS['nominal'], linewidth=0.8)
    axes[0].axhline(y=1.0, color=COLORS['earth'], linestyle='--', linewidth=1.0, alpha=0.5)
    axes[0].set_ylabel('$a$ (AU)', fontsize=11)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title('Orbital Element Evolution', fontsize=12, pad=10)
    
    axes[1].plot(time_kyr, e, '-', color=COLORS['nominal'], linewidth=0.8)
    axes[1].set_ylabel('$e$', fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(time_kyr, inc_deg, '-', color=COLORS['nominal'], linewidth=0.8)
    axes[2].set_ylabel('$i$ (°)', fontsize=11)
    axes[2].grid(True, alpha=0.3)
    
    axes[3].plot(time_kyr, omega_deg, '-', color=COLORS['nominal'], linewidth=0.8)
    axes[3].set_ylabel('$\\omega$ (°)', fontsize=11)
    axes[3].grid(True, alpha=0.3)
    
    axes[4].plot(time_kyr, Omega_deg, '-', color=COLORS['nominal'], linewidth=0.8)
    axes[4].set_ylabel('$\\Omega$ (°)', fontsize=11)
    axes[4].grid(True, alpha=0.3)
    
    axes[5].plot(time_kyr, M_deg, '-', color=COLORS['nominal'], linewidth=0.8)
    axes[5].set_ylabel('$M$ (°)', fontsize=11)
    axes[5].set_xlabel('Time (kyr)', fontsize=11)
    axes[5].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_file:
        fig.savefig(output_file, dpi=300, bbox_inches='tight')
    
    return fig


def plot_zoomed_transition(time: np.ndarray, lambda_r: np.ndarray, 
                           a: np.ndarray, e: np.ndarray,
                           t_start: float, t_end: float,
                           output_file: Optional[str] = None) -> Figure:
    """
    Zoomed-in plot of orbital transitions for detailed analysis.
    
    This function creates focused plots on specific time windows to reveal
    transition details that are lost in full-timespan plots (Paper-style detail).
    
    Parameters
    ----------
    time : np.ndarray
        Full time array (years)
    lambda_r : np.ndarray
        Relative mean longitude (radians)
    a : np.ndarray
        Semi-major axis (AU)
    e : np.ndarray
        Eccentricity
    t_start : float
        Start time for zoom window (years)
    t_end : float
        End time for zoom window (years)
    output_file : str, optional
        Output filename
    
    Returns
    -------
    fig : plt.Figure
    """
    setup_plot_style()
    
    # Create time mask for zoom window
    mask = (time >= t_start) & (time <= t_end)
    
    if not np.any(mask):
        print(f"Warning: No data found in time range [{t_start}, {t_end}]")
        return None
    
    # Extract data slice
    t_slice = time[mask]
    lambda_r_slice = np.degrees(lambda_r[mask])
    a_slice = a[mask]
    e_slice = e[mask]
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    
    # Panel 1: Relative Longitude (Resonant Angle)
    axes[0].plot(t_slice, lambda_r_slice, 'k-', linewidth=1.5)
    axes[0].axhline(0, color='blue', linestyle='--', linewidth=1.2, 
                   alpha=0.6, label='QS center (Domain I)')
    axes[0].axhline(180, color='green', linestyle='--', linewidth=1.2, 
                   alpha=0.6, label='HS center (Domain III)')
    axes[0].axhline(-180, color='green', linestyle='--', linewidth=1.2, alpha=0.6)
    axes[0].axhline(60, color='gray', linestyle=':', linewidth=1.0, alpha=0.4)
    axes[0].axhline(-60, color='gray', linestyle=':', linewidth=1.0, alpha=0.4)
    axes[0].set_ylabel(r'Resonant Angle $\lambda_r$ (°)', fontsize=12)
    axes[0].set_ylim([-200, 200])
    axes[0].grid(True, alpha=0.3, linestyle=':')
    axes[0].legend(loc='upper right', fontsize=9)
    axes[0].set_title(f'Detailed Transition Analysis: {t_start/1000:.1f} to {t_end/1000:.1f} kyr',
                     fontsize=13, fontweight='bold')
    
    # Panel 2: Semi-major Axis
    axes[1].plot(t_slice, a_slice, 'k-', linewidth=1.5)
    axes[1].axhline(1.0, color='blue', linestyle='--', linewidth=1.0, 
                   alpha=0.5, label='Earth orbit')
    axes[1].set_ylabel('Semi-major Axis $a$ (AU)', fontsize=12)
    axes[1].legend(loc='upper right', fontsize=9)
    axes[1].grid(True, alpha=0.3, linestyle=':')
    
    # Panel 3: Eccentricity
    axes[2].plot(t_slice, e_slice, 'k-', linewidth=1.5)
    axes[2].set_ylabel('Eccentricity $e$', fontsize=12)
    axes[2].set_xlabel('Time (years)', fontsize=12)
    axes[2].grid(True, alpha=0.3, linestyle=':')
    axes[2].set_ylim(bottom=0)
    
    plt.tight_layout()
    
    if output_file:
        fig.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved zoomed transition plot: {output_file}")
    
    return fig
