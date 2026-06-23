"""
Configuration Loader 

Supports loading configuration from YAML files and provides dictionary-style access. 
"""
import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional


class Config:
    """
    Configuration class 
    
    Supports attribute access and dictionary access. 
    """
    
    def __init__(self, config_dict: Dict[str, Any]):
        self._config = config_dict
        self._init_nested_configs()
    
    def _init_nested_configs(self):
        """
        Recursively convert nested dictionaries to Config objects 
        """
        for key, value in self._config.items():
            if isinstance(value, dict):
                self._config[key] = Config(value)
    
    def __getattr__(self, name: str) -> Any:
        if name.startswith('_'):
            return super().__getattr__(name)
        if name in self._config:
            return self._config[name]
        raise AttributeError(f"Config has no attribute '{name}'")
    
    def __getitem__(self, key: str) -> Any:
        return self._config[key]
    
    def __contains__(self, key: str) -> bool:
        return key in self._config
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value with default
        """
        return self._config.get(key, default)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to plain dictionary 
        """
        result = {}
        for key, value in self._config.items():
            if isinstance(value, Config):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result
    
    def __repr__(self) -> str:
        return f"Config({self._config})"


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load configuration file 
    
    Args:
        config_path: Configuration file path, default is configs/config.yaml under project root 
    
    Returns:
        Config object 
    """
    if config_path is None:
        # Default path
        project_root = Path(__file__).parent.parent.parent
        config_path = project_root / "configs" / "config.yaml"
    
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    return Config(config_dict)


def override_config(config: Config, overrides: Dict[str, Any]) -> Config:
    """
    Override configuration items
    
    Args:
        config: Original configuration
        overrides: Configuration items to override, supports dot-separated nested keys 
    
    Returns:
        New Config object 
    """
    config_dict = config.to_dict()
    
    for key, value in overrides.items():
        keys = key.split('.')
        d = config_dict
        for k in keys[:-1]:
            if k not in d:
                d[k] = {}
            d = d[k]
        d[keys[-1]] = value
    
    return Config(config_dict)
