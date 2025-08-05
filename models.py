import torch
import numpy as np
from typing import List
from detector import ObjectDetector, DetectionResult

class YOLODetector(ObjectDetector):
    def __init__(self, model_name: str = "yolov8n", device: str = "auto", confidence_threshold: float = 0.5):
        super().__init__(model_name, device, confidence_threshold)
        
    def load_model(self):
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_name)
            self.model.to(self.device)
            self.class_names = list(self.model.names.values())
            print(f"YOLOモデル '{self.model_name}' をロードしました (デバイス: {self.device})")
        except ImportError:
            raise ImportError("ultralytics パッケージをインストールしてください: pip install ultralytics")
    
    def predict(self, image: np.ndarray) -> DetectionResult:
        if self.model is None:
            raise RuntimeError("モデルがロードされていません")
        
        results = self.model.predict(image, conf=self.confidence_threshold, verbose=False)
        result = results[0]
        
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy()
        else:
            boxes = np.array([])
            scores = np.array([])
            class_ids = np.array([])
        
        return DetectionResult(
            boxes=boxes,
            scores=scores,
            class_ids=class_ids,
            class_names=self.class_names
        )

class RTDETRDetector(ObjectDetector):
    def __init__(self, model_name: str = "rtdetr-l", device: str = "auto", confidence_threshold: float = 0.5):
        super().__init__(model_name, device, confidence_threshold)
        
    def load_model(self):
        try:
            from ultralytics import RTDETR
            self.model = RTDETR(f"{self.model_name}.pt")
            self.model.to(self.device)
            self.class_names = list(self.model.names.values())
            print(f"RT-DETRモデル '{self.model_name}' をロードしました (デバイス: {self.device})")
        except ImportError:
            raise ImportError("ultralytics パッケージをインストールしてください: pip install ultralytics")
    
    def predict(self, image: np.ndarray) -> DetectionResult:
        if self.model is None:
            raise RuntimeError("モデルがロードされていません")
        
        results = self.model.predict(image, conf=self.confidence_threshold, verbose=False)
        result = results[0]
        
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy()
        else:
            boxes = np.array([])
            scores = np.array([])
            class_ids = np.array([])
        
        return DetectionResult(
            boxes=boxes,
            scores=scores,
            class_ids=class_ids,
            class_names=self.class_names
        )

class YOLOWorldDetector(ObjectDetector):
    def __init__(self, model_name: str = "yolov8s-world", device: str = "auto", confidence_threshold: float = 0.5):
        super().__init__(model_name, device, confidence_threshold)
        
    def load_model(self):
        try:
            from ultralytics import YOLOWorld
            self.model = YOLOWorld(f"{self.model_name}.pt")
            self.model.to(self.device)
            self.class_names = list(self.model.names.values())
            print(f"YOLO-Worldモデル '{self.model_name}' をロードしました (デバイス: {self.device})")
        except ImportError:
            raise ImportError("ultralytics パッケージをインストールしてください: pip install ultralytics")
    
    def set_custom_classes(self, class_names: List[str]):
        if self.model is not None:
            self.model.set_classes(class_names)
            self.class_names = class_names
    
    def predict(self, image: np.ndarray) -> DetectionResult:
        if self.model is None:
            raise RuntimeError("モデルがロードされていません")
        
        results = self.model.predict(image, conf=self.confidence_threshold, verbose=False)
        result = results[0]
        
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy()
        else:
            boxes = np.array([])
            scores = np.array([])
            class_ids = np.array([])
        
        return DetectionResult(
            boxes=boxes,
            scores=scores,
            class_ids=class_ids,
            class_names=self.class_names
        )

class ModelFactory:
    @staticmethod
    def create_detector(model_type: str, model_name: str = None, device: str = "auto", confidence_threshold: float = 0.5) -> ObjectDetector:
        model_configs = {
            "yolo": {
                "class": YOLODetector,
                "default_models": ["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x", "yolov10n", "yolov10s", "yolov10m", "yolov10l", "yolov10x"]
            },
            "rtdetr": {
                "class": RTDETRDetector,
                "default_models": ["rtdetr-l", "rtdetr-x"]
            },
            "yolo-world": {
                "class": YOLOWorldDetector,
                "default_models": ["yolov8s-world", "yolov8m-world", "yolov8l-world"]
            }
        }
        
        if model_type not in model_configs:
            raise ValueError(f"サポートされていないモデルタイプ: {model_type}")
        
        config = model_configs[model_type]
        if model_name is None:
            model_name = config["default_models"][0]
        
        detector = config["class"](model_name, device, confidence_threshold)
        detector.load_model()
        
        return detector