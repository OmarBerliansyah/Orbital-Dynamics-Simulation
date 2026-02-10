import numpy as np
import rebound
from pathlib import Path
from tqdm import tqdm
import pickle
import pandas as pd
from typing import Dict, List, Tuple, Optional


class OrbitAnalyzer:
    
    def __init__(self, archive_file_forward: str, archive_file_backward: str, n_clones: int = 10):
        self.archive_forward = archive_file_forward
        self.archive_backward = archive_file_backward
        self.n_clones = n_clones
        
        self.sa_forward = rebound.Simulationarchive(archive_file_forward)
        self.sa_backward = rebound.Simulationarchive(archive_file_backward)
        
    def extract_orbital_elements_with_clones(self, particle_base: str = '2025PN7') -> Dict:
        def extract_from_archive(archive, desc):
            temp_data = {
                'time': [],
                'a_nominal': [], 'e_nominal': [], 'inc_nominal': [],
                'Omega_nominal': [], 'omega_nominal': [], 'M_nominal': [], 'f_nominal': [],
                'x_nominal': [], 'y_nominal': [], 'z_nominal': [],
                'vx_nominal': [], 'vy_nominal': [], 'vz_nominal': [],
                'a_clones': [], 'e_clones': [], 'inc_clones': [],
                'Omega_clones': [], 'omega_clones': [], 'M_clones': [], 'f_clones': [],
                'x_clones': [], 'y_clones': [], 'z_clones': [],
                'vx_clones': [], 'vy_clones': [], 'vz_clones': []
            }
            
            for sim in tqdm(archive, desc=desc):
                temp_data['time'].append(sim.t / (2*np.pi))
                
                p_nom = sim.particles[f'{particle_base}_nominal']
                temp_data['a_nominal'].append(p_nom.a)
                temp_data['e_nominal'].append(p_nom.e)
                temp_data['inc_nominal'].append(p_nom.inc)
                temp_data['Omega_nominal'].append(p_nom.Omega)
                temp_data['omega_nominal'].append(p_nom.omega)
                temp_data['M_nominal'].append(p_nom.M)
                temp_data['f_nominal'].append(p_nom.f)
                temp_data['x_nominal'].append(p_nom.x)
                temp_data['y_nominal'].append(p_nom.y)
                temp_data['z_nominal'].append(p_nom.z)
                temp_data['vx_nominal'].append(p_nom.vx)
                temp_data['vy_nominal'].append(p_nom.vy)
                temp_data['vz_nominal'].append(p_nom.vz)
                
                current_step_clones_a = []
                current_step_clones_e = []
                current_step_clones_inc = []
                current_step_clones_Omega = []
                current_step_clones_omega = []
                current_step_clones_M = []
                current_step_clones_f = []
                current_step_clones_x = []
                current_step_clones_y = []
                current_step_clones_z = []
                current_step_clones_vx = []
                current_step_clones_vy = []
                current_step_clones_vz = []
                
                for j in range(self.n_clones):
                    p_clone = sim.particles[f'{particle_base}_clone{j:02d}']
                    current_step_clones_a.append(p_clone.a)
                    current_step_clones_e.append(p_clone.e)
                    current_step_clones_inc.append(p_clone.inc)
                    current_step_clones_Omega.append(p_clone.Omega)
                    current_step_clones_omega.append(p_clone.omega)
                    current_step_clones_M.append(p_clone.M)
                    current_step_clones_f.append(p_clone.f)
                    current_step_clones_x.append(p_clone.x)
                    current_step_clones_y.append(p_clone.y)
                    current_step_clones_z.append(p_clone.z)
                    current_step_clones_vx.append(p_clone.vx)
                    current_step_clones_vy.append(p_clone.vy)
                    current_step_clones_vz.append(p_clone.vz)
                
                temp_data['a_clones'].append(current_step_clones_a)
                temp_data['e_clones'].append(current_step_clones_e)
                temp_data['inc_clones'].append(current_step_clones_inc)
                temp_data['Omega_clones'].append(current_step_clones_Omega)
                temp_data['omega_clones'].append(current_step_clones_omega)
                temp_data['M_clones'].append(current_step_clones_M)
                temp_data['f_clones'].append(current_step_clones_f)
                temp_data['x_clones'].append(current_step_clones_x)
                temp_data['y_clones'].append(current_step_clones_y)
                temp_data['z_clones'].append(current_step_clones_z)
                temp_data['vx_clones'].append(current_step_clones_vx)
                temp_data['vy_clones'].append(current_step_clones_vy)
                temp_data['vz_clones'].append(current_step_clones_vz)
            
            return temp_data

        back_raw = extract_from_archive(self.sa_backward, "Extracting Backward")
        fwd_raw = extract_from_archive(self.sa_forward, "Extracting Forward")
        
        final_data = {}
        
        keys_1d = ['time', 'a_nominal', 'e_nominal', 'inc_nominal', 
                   'Omega_nominal', 'omega_nominal', 'M_nominal', 'f_nominal',
                   'x_nominal', 'y_nominal', 'z_nominal',
                   'vx_nominal', 'vy_nominal', 'vz_nominal']
                   
        for k in keys_1d:
            combined_list = back_raw[k][::-1] + fwd_raw[k]
            final_data[k] = np.array(combined_list)
            
        keys_clones = ['a_clones', 'e_clones', 'inc_clones', 
                       'Omega_clones', 'omega_clones', 'M_clones', 'f_clones',
                       'x_clones', 'y_clones', 'z_clones',
                       'vx_clones', 'vy_clones', 'vz_clones']
                       
        for k in keys_clones:
            combined_list = back_raw[k][::-1] + fwd_raw[k]
            final_data[k] = np.array(combined_list).T 

        elements_base = ['a', 'e', 'inc', 'Omega', 'omega', 'M', 'f',
                        'x', 'y', 'z', 'vx', 'vy', 'vz']
        for elem in elements_base:
            clones_data = final_data[f'{elem}_clones']
            final_data[f'{elem}_mean'] = np.mean(clones_data, axis=0)
            final_data[f'{elem}_std'] = np.std(clones_data, axis=0)
            final_data[f'{elem}_min'] = np.min(clones_data, axis=0)
            final_data[f'{elem}_max'] = np.max(clones_data, axis=0)
            
        return final_data
    
    def extract_earth_elements(self) -> Dict:
        def extract_earth_from_archive(archive, desc):
            temp_data = {
                'time': [], 'a': [], 'e': [], 'inc': [],
                'Omega': [], 'omega': [], 'M': [], 'f': [],
                'x': [], 'y': [], 'z': [],
                'vx': [], 'vy': [], 'vz': []
            }
            
            for sim in tqdm(archive, desc=desc):
                temp_data['time'].append(sim.t / (2*np.pi))
                
                p = sim.particles['Earth']
                temp_data['a'].append(p.a)
                temp_data['e'].append(p.e)
                temp_data['inc'].append(p.inc)
                temp_data['Omega'].append(p.Omega)
                temp_data['omega'].append(p.omega)
                temp_data['M'].append(p.M)
                temp_data['f'].append(p.f)
                temp_data['x'].append(p.x)
                temp_data['y'].append(p.y)
                temp_data['z'].append(p.z)
                temp_data['vx'].append(p.vx)
                temp_data['vy'].append(p.vy)
                temp_data['vz'].append(p.vz)
            
            return temp_data
        
        back_raw = extract_earth_from_archive(self.sa_backward, "Extracting Earth (Backward)")
        fwd_raw = extract_earth_from_archive(self.sa_forward, "Extracting Earth (Forward)")
        
        final_data = {}
        keys = ['time', 'a', 'e', 'inc', 'Omega', 'omega', 'M', 'f',
                'x', 'y', 'z', 'vx', 'vy', 'vz']
        
        for k in keys:
            combined_list = back_raw[k][::-1] + fwd_raw[k]
            final_data[k] = np.array(combined_list)
        
        return final_data
    
    def calculate_derived_parameters_with_clones(self, asteroid_data: Dict, earth_data: Dict) -> Dict:
        n = len(asteroid_data['time'])
        n_clones = asteroid_data['a_clones'].shape[0]
        
        derived = {}
        
        q_nominal = asteroid_data['a_nominal'] * (1 - asteroid_data['e_nominal'])
        Q_nominal = asteroid_data['a_nominal'] * (1 + asteroid_data['e_nominal'])
        
        q_clones = np.zeros((n_clones, n))
        Q_clones = np.zeros((n_clones, n))
        for i in range(n_clones):
            q_clones[i, :] = asteroid_data['a_clones'][i, :] * (1 - asteroid_data['e_clones'][i, :])
            Q_clones[i, :] = asteroid_data['a_clones'][i, :] * (1 + asteroid_data['e_clones'][i, :])
        
        derived['q_nominal'] = q_nominal
        derived['q_clones'] = q_clones
        derived['q_mean'] = np.mean(q_clones, axis=0)
        derived['q_std'] = np.std(q_clones, axis=0)
        derived['q_min'] = np.min(q_clones, axis=0)
        derived['q_max'] = np.max(q_clones, axis=0)
        
        derived['Q_nominal'] = Q_nominal
        derived['Q_clones'] = Q_clones
        derived['Q_mean'] = np.mean(Q_clones, axis=0)
        derived['Q_std'] = np.std(Q_clones, axis=0)
        derived['Q_min'] = np.min(Q_clones, axis=0)
        derived['Q_max'] = np.max(Q_clones, axis=0)
        
        lambda_nominal = wrap_angle(
            asteroid_data['Omega_nominal'] + asteroid_data['omega_nominal'] + asteroid_data['M_nominal'],
            0, 2*np.pi
        )
        lambda_earth = wrap_angle(
            earth_data['Omega'] + earth_data['omega'] + earth_data['M'],
            0, 2*np.pi
        )
        
        lambda_clones = np.zeros((n_clones, n))
        for i in range(n_clones):
            lambda_clones[i, :] = wrap_angle(
                asteroid_data['Omega_clones'][i, :] + 
                asteroid_data['omega_clones'][i, :] + 
                asteroid_data['M_clones'][i, :],
                0, 2*np.pi
            )
        
        derived['lambda_nominal'] = lambda_nominal
        derived['lambda_clones'] = lambda_clones
        derived['lambda_mean'] = np.mean(lambda_clones, axis=0)
        derived['lambda_std'] = np.std(lambda_clones, axis=0)
        
        lambda_r_nominal = wrap_angle(lambda_nominal - lambda_earth, -np.pi, np.pi)
        lambda_r_clones = np.zeros((n_clones, n))
        for i in range(n_clones):
            lambda_r_clones[i, :] = wrap_angle(lambda_clones[i, :] - lambda_earth, -np.pi, np.pi)
        
        derived['lambda_r_nominal'] = lambda_r_nominal
        derived['lambda_r_clones'] = lambda_r_clones
        derived['lambda_r_mean'] = np.mean(lambda_r_clones, axis=0)
        derived['lambda_r_std'] = np.std(lambda_r_clones, axis=0)
        
        delta_a_nominal = asteroid_data['a_nominal'] - earth_data['a']
        delta_a_clones = np.zeros((n_clones, n))
        for i in range(n_clones):
            delta_a_clones[i, :] = asteroid_data['a_clones'][i, :] - earth_data['a']
        
        derived['delta_a_nominal'] = delta_a_nominal
        derived['delta_a_clones'] = delta_a_clones
        derived['delta_a_mean'] = np.mean(delta_a_clones, axis=0)
        derived['delta_a_std'] = np.std(delta_a_clones, axis=0)
        
        planet_data = {
            'Earth': 1.0,
            'Jupiter': 5.2044,
            'Venus': 0.7233,
            'Mars': 1.5237
        }
        
        for planet_name, a_planet in planet_data.items():
            T_nominal = calculate_tisserand(
                asteroid_data['a_nominal'],
                asteroid_data['e_nominal'],
                asteroid_data['inc_nominal'],
                a_planet
            )
            
            T_clones = np.zeros((n_clones, n))
            for i in range(n_clones):
                T_clones[i, :] = calculate_tisserand(
                    asteroid_data['a_clones'][i, :],
                    asteroid_data['e_clones'][i, :],
                    asteroid_data['inc_clones'][i, :],
                    a_planet
                )
            
            key = f'T_{planet_name.lower()}'
            derived[f'{key}_nominal'] = T_nominal
            derived[f'{key}_clones'] = T_clones
            derived[f'{key}_mean'] = np.mean(T_clones, axis=0)
            derived[f'{key}_std'] = np.std(T_clones, axis=0)
        
        ex_nominal = asteroid_data['e_nominal'] * np.cos(asteroid_data['omega_nominal'])
        ey_nominal = asteroid_data['e_nominal'] * np.sin(asteroid_data['omega_nominal'])
        ex_earth = earth_data['e'] * np.cos(earth_data['omega'])
        ey_earth = earth_data['e'] * np.sin(earth_data['omega'])
        
        ex_r_nominal = ex_nominal - ex_earth
        ey_r_nominal = ey_nominal - ey_earth
        e_r_nominal = np.sqrt(ex_r_nominal**2 + ey_r_nominal**2)
        omega_r_nominal = np.arctan2(ey_r_nominal, ex_r_nominal)
        
        e_r_clones = np.zeros((n_clones, n))
        omega_r_clones = np.zeros((n_clones, n))
        for i in range(n_clones):
            ex_clone = asteroid_data['e_clones'][i, :] * np.cos(asteroid_data['omega_clones'][i, :])
            ey_clone = asteroid_data['e_clones'][i, :] * np.sin(asteroid_data['omega_clones'][i, :])
            ex_r = ex_clone - ex_earth
            ey_r = ey_clone - ey_earth
            e_r_clones[i, :] = np.sqrt(ex_r**2 + ey_r**2)
            omega_r_clones[i, :] = np.arctan2(ey_r, ex_r)
        
        derived['e_r_nominal'] = e_r_nominal
        derived['e_r_clones'] = e_r_clones
        derived['e_r_mean'] = np.mean(e_r_clones, axis=0)
        derived['e_r_std'] = np.std(e_r_clones, axis=0)
        
        derived['omega_r_nominal'] = omega_r_nominal
        derived['omega_r_clones'] = omega_r_clones
        
        H_K_nominal = np.sqrt(np.maximum(1 - asteroid_data['e_nominal']**2, 0)) * np.cos(asteroid_data['inc_nominal'])
        H_K_clones = np.zeros((n_clones, n))
        for i in range(n_clones):
            # Hitung term di dalam akar, set negatif jadi 0 (untuk orbit hyperbolic)
            term = 1 - asteroid_data['e_clones'][i, :]**2
            term = np.maximum(term, 0)
            H_K_clones[i, :] = np.sqrt(term) * np.cos(asteroid_data['inc_clones'][i, :])
        
        derived['H_K_nominal'] = H_K_nominal
        derived['H_K_clones'] = H_K_clones
        derived['H_K_mean'] = np.mean(H_K_clones, axis=0)
        derived['H_K_std'] = np.std(H_K_clones, axis=0)
        
        dx_nominal = asteroid_data['x_nominal'] - earth_data['x']
        dy_nominal = asteroid_data['y_nominal'] - earth_data['y']
        dz_nominal = asteroid_data['z_nominal'] - earth_data['z']
        d_earth_nominal = np.sqrt(dx_nominal**2 + dy_nominal**2 + dz_nominal**2)
        
        d_earth_clones = np.zeros((n_clones, n))
        for i in range(n_clones):
            dx = asteroid_data['x_clones'][i, :] - earth_data['x']
            dy = asteroid_data['y_clones'][i, :] - earth_data['y']
            dz = asteroid_data['z_clones'][i, :] - earth_data['z']
            d_earth_clones[i, :] = np.sqrt(dx**2 + dy**2 + dz**2)
        
        derived['d_earth_nominal'] = d_earth_nominal
        derived['d_earth_clones'] = d_earth_clones
        derived['d_earth_mean'] = np.mean(d_earth_clones, axis=0)
        derived['d_earth_std'] = np.std(d_earth_clones, axis=0)
        derived['d_earth_min'] = np.min(d_earth_clones, axis=0)
        
        x_rot_nominal, y_rot_nominal = transform_to_corotating(
            asteroid_data['x_nominal'],
            asteroid_data['y_nominal'],
            earth_data['x'],
            earth_data['y'],
            lambda_earth
        )
        
        x_rot_clones = np.zeros((n_clones, n))
        y_rot_clones = np.zeros((n_clones, n))
        for i in range(n_clones):
            x_rot_clones[i, :], y_rot_clones[i, :] = transform_to_corotating(
                asteroid_data['x_clones'][i, :],
                asteroid_data['y_clones'][i, :],
                earth_data['x'],
                earth_data['y'],
                lambda_earth
            )
        
        derived['x_rot_nominal'] = x_rot_nominal
        derived['x_rot_clones'] = x_rot_clones
        derived['x_rot_mean'] = np.mean(x_rot_clones, axis=0)
        derived['x_rot_std'] = np.std(x_rot_clones, axis=0)
        
        derived['y_rot_nominal'] = y_rot_nominal
        derived['y_rot_clones'] = y_rot_clones
        derived['y_rot_mean'] = np.mean(y_rot_clones, axis=0)
        derived['y_rot_std'] = np.std(y_rot_clones, axis=0)
        
        return derived
    
    def save_extracted_data(self, asteroid_data: Dict, earth_data: Dict, 
                           derived_params: Dict, output_dir: str = 'data/results/'):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        with open(output_path / 'asteroid_data.pkl', 'wb') as f:
            pickle.dump(asteroid_data, f)
        
        with open(output_path / 'earth_data.pkl', 'wb') as f:
            pickle.dump(earth_data, f)
        
        with open(output_path / 'derived_params.pkl', 'wb') as f:
            pickle.dump(derived_params, f)
        
        nominal_df = pd.DataFrame({
            'time': asteroid_data['time'],
            'a': asteroid_data['a_nominal'],
            'e': asteroid_data['e_nominal'],
            'inc': np.degrees(asteroid_data['inc_nominal']),
            'q': derived_params['q_nominal'],
            'Q': derived_params['Q_nominal'],
            'd_earth': derived_params['d_earth_nominal'],
        })
        nominal_df.to_csv(output_path / 'nominal_trajectory.csv', index=False)


class TransitionDetector:
    """Detect and analyze orbital transitions with probabilistic analysis."""
    
    def __init__(self, asteroid_data: Dict, earth_data: Dict, 
                 derived_params: Dict, n_clones: int = 10):
        self.ast = asteroid_data
        self.earth = earth_data
        self.derived = derived_params
        self.n_clones = n_clones
    
    def detect_nea_classification_transitions_probabilistic(self) -> Dict:
        n_time = len(self.ast['time'])
        
        classifications = {}
        classifications['nominal'] = np.empty(n_time, dtype='U20')
        classifications['clones'] = np.empty((self.n_clones, n_time), dtype='U20')
        
        for t in range(n_time):
            classifications['nominal'][t] = classify_nea(
                self.ast['a_nominal'][t], 
                self.ast['e_nominal'][t]
            )
        
        for i in range(self.n_clones):
            for t in range(n_time):
                classifications['clones'][i, t] = classify_nea(
                    self.ast['a_clones'][i, t],
                    self.ast['e_clones'][i, t]
                )
        
        nominal_trans = []
        for t in range(1, n_time):
            if classifications['nominal'][t] != classifications['nominal'][t-1]:
                nominal_trans.append({
                    'time': self.ast['time'][t],
                    'from': classifications['nominal'][t-1],
                    'to': classifications['nominal'][t]
                })
        
        transition_counts = {}
        
        for i in range(self.n_clones):
            for t in range(1, n_time):
                if classifications['clones'][i, t] != classifications['clones'][i, t-1]:
                    trans_key = f"{classifications['clones'][i, t-1]} → {classifications['clones'][i, t]}"
                    
                    if trans_key not in transition_counts:
                        transition_counts[trans_key] = []
                    
                    transition_counts[trans_key].append(self.ast['time'][t])
        
        statistics = {}
        for trans_key, times in transition_counts.items():
            statistics[trans_key] = {
                'probability': len(times) / self.n_clones * 100,
                'n_occurrences': len(times),
                'median_time': np.median(times),
                'mean_time': np.mean(times),
                'std_time': np.std(times),
                'time_range': (np.min(times), np.max(times)),
                'confidence_interval_95': (
                    np.percentile(times, 2.5),
                    np.percentile(times, 97.5)
                )
            }
        
        return {
            'nominal_transitions': nominal_trans,
            'transition_statistics': statistics,
            'all_transition_times': transition_counts,
            'classifications': classifications
        }
    
    def detect_coorbital_periods_with_statistics(self, threshold: float = 0.03) -> Dict:
        nominal_coorbital = np.abs(self.derived['delta_a_nominal']) < threshold
        nominal_periods = self._extract_periods(
            self.ast['time'], 
            nominal_coorbital
        )
        
        clone_periods_all = []
        for i in range(self.n_clones):
            clone_coorbital = np.abs(self.derived['delta_a_clones'][i, :]) < threshold
            clone_periods = self._extract_periods(
                self.ast['time'],
                clone_coorbital
            )
            clone_periods_all.append(clone_periods)
        
        all_durations = []
        for clone_periods in clone_periods_all:
            for period in clone_periods:
                all_durations.append(period['duration'])
        
        statistics = {
            'mean_duration': np.mean(all_durations) if all_durations else 0,
            'std_duration': np.std(all_durations) if all_durations else 0,
            'min_duration': np.min(all_durations) if all_durations else 0,
            'max_duration': np.max(all_durations) if all_durations else 0,
            'n_clones_coorbital': sum([len(cp) > 0 for cp in clone_periods_all]),
            'probability_coorbital': sum([len(cp) > 0 for cp in clone_periods_all]) / self.n_clones * 100
        }
        
        return {
            'nominal_periods': nominal_periods,
            'clone_periods': clone_periods_all,
            'statistics': statistics
        }
    
    def _extract_periods(self, time: np.ndarray, mask: np.ndarray) -> List[Dict]:
        periods = []
        in_period = False
        start_time = None
        
        for i in range(len(time)):
            if mask[i] and not in_period:
                start_time = time[i]
                in_period = True
            elif not mask[i] and in_period:
                periods.append({
                    'start': start_time,
                    'end': time[i-1],
                    'duration': time[i-1] - start_time
                })
                in_period = False
        
        if in_period:
            periods.append({
                'start': start_time,
                'end': time[-1],
                'duration': time[-1] - start_time
            })
        
        return periods
    
    def detect_qshs_transitions_with_statistics(self, window_size: int = 100) -> Dict:
        n_time = len(self.ast['time'])
        
        configs_nominal = np.empty(n_time, dtype='U30')
        configs_clones = np.empty((self.n_clones, n_time), dtype='U30')
        
        half_window = window_size // 2
        
        for t in range(n_time):
            start_idx = max(0, t - half_window)
            end_idx = min(n_time, t + half_window)
            
            lambda_r_window = self.derived['lambda_r_nominal'][start_idx:end_idx]
            configs_nominal[t] = classify_coorbital_config(lambda_r_window)
        
        for i in range(self.n_clones):
            for t in range(n_time):
                start_idx = max(0, t - half_window)
                end_idx = min(n_time, t + half_window)
                
                lambda_r_window = self.derived['lambda_r_clones'][i, start_idx:end_idx]
                configs_clones[i, t] = classify_coorbital_config(lambda_r_window)
        
        nominal_trans = []
        for t in range(1, n_time):
            if configs_nominal[t] != configs_nominal[t-1]:
                nominal_trans.append({
                    'time': self.ast['time'][t],
                    'from': configs_nominal[t-1],
                    'to': configs_nominal[t]
                })
        
        transition_counts = {}
        
        for i in range(self.n_clones):
            for t in range(1, n_time):
                if configs_clones[i, t] != configs_clones[i, t-1]:
                    trans_key = f"{configs_clones[i, t-1]} → {configs_clones[i, t]}"
                    
                    if trans_key not in transition_counts:
                        transition_counts[trans_key] = []
                    
                    transition_counts[trans_key].append(self.ast['time'][t])
        
        statistics = {}
        for trans_key, times in transition_counts.items():
            statistics[trans_key] = {
                'probability': len(times) / self.n_clones * 100,
                'n_occurrences': len(times),
                'median_time': np.median(times),
                'mean_time': np.mean(times),
                'std_time': np.std(times)
            }
        
        return {
            'nominal_transitions': nominal_trans,
            'transition_statistics': statistics,
            'all_transition_times': transition_counts,
            'configurations': {'nominal': configs_nominal, 'clones': configs_clones}
        }
    
    def identify_namouni_domains_probabilistic(self) -> Dict:
        n_time = len(self.ast['time'])
        
        domains_nominal = []
        for t in range(n_time):
            e = self.ast['e_nominal'][t]
            lambda_r = self.derived['lambda_r_nominal'][t]
            domain = self._classify_namouni_domain(e, lambda_r)
            domains_nominal.append(domain)
        
        domains_clones = []
        for i in range(self.n_clones):
            clone_domains = []
            for t in range(n_time):
                e = self.ast['e_clones'][i, t]
                lambda_r = self.derived['lambda_r_clones'][i, t]
                domain = self._classify_namouni_domain(e, lambda_r)
                clone_domains.append(domain)
            domains_clones.append(clone_domains)
        
        unique_domains = set(domains_nominal)
        for clone_domains in domains_clones:
            unique_domains.update(clone_domains)
        
        domain_statistics = {}
        for domain in unique_domains:
            nominal_count = domains_nominal.count(domain)
            
            clone_counts = [clone_domains.count(domain) for clone_domains in domains_clones]
            
            domain_statistics[domain] = {
                'nominal_fraction': nominal_count / n_time * 100,
                'clone_fraction_mean': np.mean([c / n_time * 100 for c in clone_counts]),
                'clone_fraction_std': np.std([c / n_time * 100 for c in clone_counts]),
                'occurrence_probability': sum([c > 0 for c in clone_counts]) / self.n_clones * 100
            }
        
        return {
            'nominal_domains': domains_nominal,
            'clone_domains': domains_clones,
            'statistics': domain_statistics
        }
    
    def _classify_namouni_domain(self, e: float, lambda_r: float) -> str:
        lambda_r_deg = np.degrees(lambda_r)
        
        if abs(lambda_r_deg) < 30:
            return "QS Region"
        elif 30 <= abs(lambda_r_deg) < 90:
            return "Transition Region"
        elif 90 <= abs(lambda_r_deg) < 150:
            return "HS Wide Region"
        else:
            return "HS Narrow Region"
    
    def generate_summary_report(self) -> Dict:
        summary = {}
        
        summary['orbital_statistics'] = {
            'a': {
                'nominal_mean': np.mean(self.ast['a_nominal']),
                'clone_mean': self.ast['a_mean'],
                'clone_std': self.ast['a_std'],
                'range': (self.ast['a_min'], self.ast['a_max'])
            },
            'e': {
                'nominal_mean': np.mean(self.ast['e_nominal']),
                'clone_mean': self.ast['e_mean'],
                'clone_std': self.ast['e_std'],
                'range': (self.ast['e_min'], self.ast['e_max'])
            },
            'inc': {
                'nominal_mean': np.degrees(np.mean(self.ast['inc_nominal'])),
                'clone_mean': np.degrees(self.ast['inc_mean']),
                'clone_std': np.degrees(self.ast['inc_std']),
            }
        }
        
        nea_results = self.detect_nea_classification_transitions_probabilistic()
        summary['nea_transitions'] = nea_results
        
        coorbital_results = self.detect_coorbital_periods_with_statistics()
        summary['coorbital_periods'] = coorbital_results
        
        qshs_results = self.detect_qshs_transitions_with_statistics()
        summary['qshs_transitions'] = qshs_results
        
        summary['tisserand'] = {
            'earth_mean': np.mean(self.derived['T_earth_nominal']),
            'jupiter_mean': np.mean(self.derived['T_jupiter_nominal']),
        }
        
        min_distance_idx = np.argmin(self.derived['d_earth_nominal'])
        summary['closest_approach'] = {
            'distance_au': self.derived['d_earth_nominal'][min_distance_idx],
            'time_years': self.ast['time'][min_distance_idx]
        }
        
        namouni_results = self.identify_namouni_domains_probabilistic()
        summary['namouni_domains'] = namouni_results
        
        return summary
    
    def save_summary(self, summary: Dict, output_file: str = 'data/results/summary.txt'):
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("2025 PN7 ORBITAL DYNAMICS ANALYSIS SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("ORBITAL ELEMENT STATISTICS\n")
            f.write("-" * 80 + "\n")
            stats = summary['orbital_statistics']
            f.write(f"Semi-major axis (AU):\n")
            f.write(f"  Nominal mean: {stats['a']['nominal_mean']:.6f}\n")
            f.write(f"  Clone mean:   {np.mean(stats['a']['clone_mean']):.6f} ± {np.mean(stats['a']['clone_std']):.6f}\n")
            f.write(f"  Range:        [{np.min(stats['a']['range'][0]):.6f}, {np.max(stats['a']['range'][1]):.6f}]\n\n")
            
            f.write(f"Eccentricity:\n")
            f.write(f"  Nominal mean: {stats['e']['nominal_mean']:.6f}\n")
            f.write(f"  Clone mean:   {np.mean(stats['e']['clone_mean']):.6f} ± {np.mean(stats['e']['clone_std']):.6f}\n")
            f.write(f"  Range:        [{np.min(stats['e']['range'][0]):.6f}, {np.max(stats['e']['range'][1]):.6f}]\n\n")
            
            f.write(f"Inclination (degrees):\n")
            f.write(f"  Nominal mean: {stats['inc']['nominal_mean']:.3f}\n")
            f.write(f"  Clone mean:   {np.mean(stats['inc']['clone_mean']):.3f} ± {np.mean(stats['inc']['clone_std']):.3f}\n\n")
            
            f.write("\nNEA CLASSIFICATION TRANSITIONS\n")
            f.write("-" * 80 + "\n")
            nea = summary['nea_transitions']
            f.write(f"Nominal transitions: {len(nea['nominal_transitions'])}\n")
            for trans in nea['nominal_transitions'][:5]:
                f.write(f"  {trans['time']:>10.2f} yr: {trans['from']:>15s} → {trans['to']:>15s}\n")
            
            f.write("\nTransition Statistics (across clones):\n")
            for key, stats in list(nea['transition_statistics'].items())[:5]:
                f.write(f"  {key}:\n")
                f.write(f"    Probability: {stats['probability']:.1f}%\n")
                f.write(f"    Mean time:   {stats['mean_time']:.2f} yr\n")
            
            f.write("\nCO-ORBITAL PERIODS\n")
            f.write("-" * 80 + "\n")
            coorb = summary['coorbital_periods']
            f.write(f"Nominal periods: {len(coorb['nominal_periods'])}\n")
            f.write(f"Statistics:\n")
            f.write(f"  Mean duration:  {coorb['statistics']['mean_duration']:.2f} yr\n")
            f.write(f"  Std duration:   {coorb['statistics']['std_duration']:.2f} yr\n")
            f.write(f"  Probability:    {coorb['statistics']['probability_coorbital']:.1f}%\n")
            
            f.write("\nCLOSEST APPROACH TO EARTH\n")
            f.write("-" * 80 + "\n")
            closest = summary['closest_approach']
            f.write(f"Distance: {closest['distance_au']:.6f} AU\n")
            f.write(f"Time:     {closest['time_years']:.2f} years\n")
            
            f.write("\nTISSERAND PARAMETERS\n")
            f.write("-" * 80 + "\n")
            tiss = summary['tisserand']
            f.write(f"T_Earth:   {tiss['earth_mean']:.6f}\n")
            f.write(f"T_Jupiter: {tiss['jupiter_mean']:.6f}\n")
    
    def save_all_results(self, output_dir: str = 'data/results/'):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        summary = self.generate_summary_report()
        
        self.save_summary(summary, str(output_path / 'summary.txt'))
        
        with open(output_path / 'full_analysis.pkl', 'wb') as f:
            pickle.dump(summary, f)


def wrap_angle(angle_rad: np.ndarray, range_min: float = -np.pi, 
               range_max: float = np.pi) -> np.ndarray:
    """Wrap angles to specified range."""
    range_width = range_max - range_min
    wrapped = ((angle_rad - range_min) % range_width) + range_min
    return wrapped


def calculate_tisserand(a: np.ndarray, e: np.ndarray, inc: np.ndarray, 
                       a_planet: float) -> np.ndarray:
    """Calculate Tisserand parameter relative to planet."""
    T = (a_planet / a) + 2 * np.sqrt((a / a_planet) * (1 - e**2)) * np.cos(inc)
    return T


def transform_to_corotating(x_ast: np.ndarray, y_ast: np.ndarray,
                            x_earth: np.ndarray, y_earth: np.ndarray,
                            lambda_earth: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Transform to Sun-Earth co-rotating frame."""
    cos_lambda = np.cos(-lambda_earth)
    sin_lambda = np.sin(-lambda_earth)
    
    x_ast_rel = x_ast - x_earth
    y_ast_rel = y_ast - y_earth
    
    x_rot = x_ast_rel * cos_lambda - y_ast_rel * sin_lambda
    y_rot = x_ast_rel * sin_lambda + y_ast_rel * cos_lambda
    
    return x_rot, y_rot


def classify_nea(a: float, e: float) -> str:
    """Classify NEA type based on orbital elements."""
    q = a * (1 - e)
    Q = a * (1 + e)
    
    if Q < 0.983:
        return "Atira"
    elif a < 1.0 and Q > 0.983:
        return "Aten"
    elif a >= 1.0 and q < 1.017:
        return "Apollo"
    elif 1.017 < q < 1.3:
        return "Amor"
    else:
        return "Main Belt / Other"


def classify_coorbital_config(lambda_r_window: np.ndarray) -> str:
    """Classify co-orbital configuration from λ_r time series."""
    lambda_r_deg = np.degrees(lambda_r_window)
    
    lib_range = np.max(lambda_r_deg) - np.min(lambda_r_deg)
    lib_center = (np.max(lambda_r_deg) + np.min(lambda_r_deg)) / 2
    
    if lib_range > 300:
        return "Passing/Circulation"
    elif lib_range < 120:
        if abs(lib_center) < 30 or abs(abs(lib_center) - 180) < 30:
            return "Quasi-Satellite"
        else:
            return "Horseshoe (narrow)"
    else:
        return "Horseshoe (wide)"
