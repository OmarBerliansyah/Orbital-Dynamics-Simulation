import yaml
import numpy as np
import pickle
import logging
from pathlib import Path
from typing import Dict, Any, Union, Tuple

logger = logging.getLogger(__name__)


def load_config(config_path: str = 'config/simulation_config.yaml') -> Dict[str, Any]:
    config_file = Path(config_path)
    
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    try:
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
        
        logger.info(f"Configuration loaded from {config_path}")
        return config
    
    except yaml.YAMLError as e:
        logger.error(f"Error parsing YAML file: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error loading config: {e}")
        raise


def wrap_angle(angle: Union[float, np.ndarray], 
               range_min: float = -np.pi, 
               range_max: float = np.pi) -> Union[float, np.ndarray]:
    range_width = range_max - range_min
    wrapped = angle - range_width * np.floor((angle - range_min) / range_width)
    return wrapped


def years_to_2pi(years: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    return years * 2 * np.pi


def twopi_to_years(twopi: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    return twopi / (2 * np.pi)