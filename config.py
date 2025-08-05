from dataclasses import dataclass
from typing import List, Optional
import json

@dataclass
class DetectionConfig:
    model_type: str = "yolo"
    model_name: Optional[str] = None
    device: str = "auto"
    confidence_threshold: float = 0.5
    camera_id: int = 0
    target_fps: float = 30.0
    target_classes: List[str] = None
    frame_width: int = 640
    frame_height: int = 480
    
    def __post_init__(self):
        if self.target_classes is None:
            self.target_classes = ["person", "car", "bicycle", "motorbike", "bus", "truck"]
    
    @classmethod
    def from_json(cls, json_path: str) -> 'DetectionConfig':
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(**data)
    
    def to_json(self, json_path: str):
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.__dict__, f, indent=2, ensure_ascii=False)

class ConfigManager:
    DEFAULT_CONFIG_PATH = "detection_config.json"
    
    @staticmethod
    def create_default_config() -> DetectionConfig:
        return DetectionConfig()
    
    @staticmethod
    def load_config(config_path: str = None) -> DetectionConfig:
        if config_path is None:
            config_path = ConfigManager.DEFAULT_CONFIG_PATH
        
        try:
            return DetectionConfig.from_json(config_path)
        except FileNotFoundError:
            print(f"設定ファイル '{config_path}' が見つかりません。デフォルト設定を使用します。")
            config = ConfigManager.create_default_config()
            config.to_json(config_path)
            return config
    
    @staticmethod
    def save_config(config: DetectionConfig, config_path: str = None):
        if config_path is None:
            config_path = ConfigManager.DEFAULT_CONFIG_PATH
        config.to_json(config_path)