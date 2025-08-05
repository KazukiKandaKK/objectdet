import cv2
import torch
import numpy as np
import time
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

@dataclass
class DetectionResult:
    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    class_names: List[str]

class ObjectDetector:
    def __init__(self, model_name: str = "yolov8n", device: str = "auto", confidence_threshold: float = 0.5):
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.device = self._get_device(device)
        self.model = None
        self.class_names = []
        self.target_classes = set()
        
    def _get_device(self, device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)
    
    def load_model(self):
        raise NotImplementedError("Subclasses must implement load_model method")
    
    def predict(self, image: np.ndarray) -> DetectionResult:
        raise NotImplementedError("Subclasses must implement predict method")
    
    def set_target_classes(self, class_names: List[str]):
        self.target_classes = set(class_names)
    
    def draw_detections(self, image: np.ndarray, result: DetectionResult) -> Tuple[np.ndarray, Dict[str, int]]:
        counts = {}
        
        for i, (box, score, class_id) in enumerate(zip(result.boxes, result.scores, result.class_ids)):
            if score < self.confidence_threshold:
                continue
                
            class_name = result.class_names[int(class_id)]
            
            if self.target_classes and class_name not in self.target_classes:
                continue
            
            counts[class_name] = counts.get(class_name, 0) + 1
            
            x1, y1, x2, y2 = map(int, box)
            
            color = self._get_color(int(class_id))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            label = f"{class_name}: {score:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(image, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), color, -1)
            cv2.putText(image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return image, counts
    
    def _get_color(self, class_id: int) -> Tuple[int, int, int]:
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), 
                 (0, 255, 255), (128, 0, 128), (255, 165, 0), (0, 128, 128), (128, 128, 0)]
        return colors[class_id % len(colors)]

class RealtimeDetectionSystem:
    def __init__(self, detector: ObjectDetector, camera_id: int = 0, target_fps: float = 30.0):
        self.detector = detector
        self.camera_id = camera_id
        self.target_fps = target_fps
        self.cap = None
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0.0
        
    def initialize_camera(self) -> bool:
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            return False
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        
        return True
    
    def update_fps(self):
        self.fps_counter += 1
        current_time = time.time()
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def draw_info(self, image: np.ndarray, counts: Dict[str, int]):
        height, width = image.shape[:2]
        
        fps_text = f"FPS: {self.current_fps:.1f}"
        cv2.putText(image, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        y_offset = 70
        for class_name, count in counts.items():
            count_text = f"{class_name}: {count}"
            cv2.putText(image, count_text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            y_offset += 35
    
    def run(self):
        if not self.initialize_camera():
            print("カメラを初期化できませんでした")
            return
        
        print(f"リアルタイム物体検出を開始します (デバイス: {self.detector.device})")
        print("'q'キーで終了")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                result = self.detector.predict(frame)
                
                frame_with_detections, counts = self.detector.draw_detections(frame, result)
                
                self.draw_info(frame_with_detections, counts)
                
                cv2.imshow('Real-time Object Detection', frame_with_detections)
                
                self.update_fps()
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        finally:
            self.cap.release()
            cv2.destroyAllWindows()