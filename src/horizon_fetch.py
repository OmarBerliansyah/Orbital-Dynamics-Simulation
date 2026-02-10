import numpy as np
import pickle
import pandas as pd
import logging
from pathlib import Path
from typing import Dict, List, Optional
from astroquery.jplhorizons import Horizons
from astropy.time import Time

logger = logging.getLogger(__name__)

K_GAUSSIAN = 0.01720209895

PLANET_MASSES = {
    'Mercury': 1.660137e-7,
    'Venus': 2.447838e-6,
    'Earth': 3.003467e-6,
    'Mars': 3.227151e-7,
    'Jupiter': 9.547919e-4,
    'Saturn': 2.858856e-4,
    'Uranus': 4.366244e-5,
    'Neptune': 5.151389e-5,
    'Moon': 3.694303e-8,
}

PLANET_IDS = {
    'Mercury': '199', 'Venus': '299', 'Earth': '399', 'Mars': '499',
    'Jupiter': '599', 'Saturn': '699', 'Uranus': '799', 'Neptune': '899',
}


def fetch_planet_state_vectors(epoch_jd: float, center: str = '@sun',
                               refplane: str = 'ecliptic',
                               planets: Optional[List[str]] = None) -> Dict:
    if planets is None:
        planets = list(PLANET_IDS.keys())
    
    planet_data = {}
    velocity_scale = 1.0 / K_GAUSSIAN
    
    for planet_name in planets:
        planet_id = PLANET_IDS[planet_name]
        obj = Horizons(id=planet_id, location=center, epochs=epoch_jd, id_type='majorbody')
        vectors = obj.vectors(refplane=refplane)
        
        planet_data[planet_name] = {
            'x': float(vectors['x'][0]), 
            'y': float(vectors['y'][0]), 
            'z': float(vectors['z'][0]),
            'vx': float(vectors['vx'][0]) * velocity_scale, 
            'vy': float(vectors['vy'][0]) * velocity_scale, 
            'vz': float(vectors['vz'][0]) * velocity_scale,
            'mass': PLANET_MASSES[planet_name]
        }
    return planet_data


def fetch_moon_state_vector(epoch_jd: float, center: str = '@sun', 
                            refplane: str = 'ecliptic') -> Dict:
    obj = Horizons(id='301', location=center, epochs=epoch_jd, id_type='majorbody')
    vectors = obj.vectors(refplane=refplane)
    
    velocity_scale = 1.0 / K_GAUSSIAN
    
    return {
        'x': float(vectors['x'][0]), 
        'y': float(vectors['y'][0]), 
        'z': float(vectors['z'][0]),
        'vx': float(vectors['vx'][0]) * velocity_scale, 
        'vy': float(vectors['vy'][0]) * velocity_scale, 
        'vz': float(vectors['vz'][0]) * velocity_scale,
        'mass': PLANET_MASSES['Moon']
    }


def fetch_asteroid_elements(name: str = "2025 PN7", epoch_jd: float = 2461000.5,
                            from_config: bool = False, config_data: Optional[Dict] = None) -> Dict:
    if from_config:
        if config_data is None:
            raise ValueError("config_data must be provided when from_config=True")
        return config_data['ASTEROID_ELEMENTS'].copy()
    
    obj = Horizons(id=name, location='@sun', epochs=epoch_jd, id_type='smallbody')
    elem = obj.elements()
    
    return {
        'name': name,
        'a': float(elem['a'][0]),
        'e': float(elem['e'][0]),
        'inc': float(elem['incl'][0]),
        'Omega': float(elem['Omega'][0]),
        'omega': float(elem['w'][0]),
        'M': float(elem['M'][0]),
    }


def save_initial_conditions(data: Dict, filename: str = 'data/raw/initial_conditions.pkl',
                           save_csv: bool = True) -> None:
    """Save initial conditions to pickle and CSV."""
    filepath = Path(filename)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    logger.info(f"Saved to {filepath}")
    
    if save_csv:
        csv_path = filepath.with_suffix('.csv')
        planet_rows = []
        for name, state in data.items():
            if isinstance(state, dict) and 'x' in state:
                planet_rows.append({
                    'Body': name, 'x': state['x'], 'y': state['y'], 'z': state['z'],
                    'vx': state['vx'], 'vy': state['vy'], 'vz': state['vz'],
                    'mass': state.get('mass', 0.0)
                })
        if planet_rows:
            pd.DataFrame(planet_rows).to_csv(csv_path, index=False, float_format='%.12f')


def fetch_all_initial_conditions(epoch_jd: float = 2461000.5,
                                 config_path: str = 'config/simulation_config.yaml',
                                 output_file: str = 'data/raw/initial_conditions.pkl') -> Dict:
    """Fetch all initial conditions and save to file."""
    from src.utils import load_config
    
    # Convert JD to ISO calendar date
    t_obj = Time(epoch_jd, format='jd')
    
    data = {
        'epoch_jd': epoch_jd,
        'epoch_iso': t_obj.iso,  # Calendar date string
        'reference_frame': 'heliocentric IAU76/J2000 ecliptic'
    }
    
    # Fetch planets and Moon
    data.update(fetch_planet_state_vectors(epoch_jd))
    data['Moon'] = fetch_moon_state_vector(epoch_jd)
    
    # Fetch asteroid
    try:
        config = load_config(config_path)
    except:
        config = None
    
    data['asteroid_elements'] = fetch_asteroid_elements("2025 PN7", epoch_jd, 
                                                        from_config=False, config_data=config)
    
    save_initial_conditions(data, output_file)
    return data
