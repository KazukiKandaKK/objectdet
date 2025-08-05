#!/usr/bin/env python3
import argparse
import sys
from config import DetectionConfig, ConfigManager
from models import ModelFactory
from detector import RealtimeDetectionSystem

def main():
    parser = argparse.ArgumentParser(description="リアルタイム物体検出システム")
    parser.add_argument("--config", type=str, help="設定ファイルのパス")
    parser.add_argument("--model-type", type=str, choices=["yolo", "rtdetr", "yolo-world"], 
                       help="使用するモデルタイプ")
    parser.add_argument("--model-name", type=str, help="使用するモデル名")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], 
                       help="使用するデバイス")
    parser.add_argument("--confidence", type=float, help="信頼度閾値 (0.0-1.0)")
    parser.add_argument("--camera", type=int, help="カメラID")
    parser.add_argument("--target-classes", nargs="+", help="検出対象クラス")
    parser.add_argument("--list-models", action="store_true", help="利用可能なモデルを表示")
    
    args = parser.parse_args()
    
    if args.list_models:
        print_available_models()
        return
    
    config = ConfigManager.load_config(args.config)
    
    if args.model_type:
        config.model_type = args.model_type
    if args.model_name:
        config.model_name = args.model_name
    if args.device:
        config.device = args.device
    if args.confidence:
        config.confidence_threshold = args.confidence
    if args.camera is not None:
        config.camera_id = args.camera
    if args.target_classes:
        config.target_classes = args.target_classes
    
    try:
        detector = ModelFactory.create_detector(
            config.model_type, 
            config.model_name, 
            config.device, 
            config.confidence_threshold
        )
        
        if config.target_classes:
            detector.set_target_classes(config.target_classes)
            print(f"検出対象クラス: {', '.join(config.target_classes)}")
        
        system = RealtimeDetectionSystem(detector, config.camera_id, config.target_fps)
        system.run()
        
    except KeyboardInterrupt:
        print("\n検出を停止しています...")
    except Exception as e:
        print(f"エラーが発生しました: {e}")
        sys.exit(1)

def print_available_models():
    print("利用可能なモデル:")
    print("\nYOLO:")
    print("  - yolov8n (最速)")
    print("  - yolov8s")
    print("  - yolov8m")
    print("  - yolov8l")
    print("  - yolov8x (最高精度)")
    print("  - yolov10n (最新)")
    print("  - yolov10s")
    print("  - yolov10m")
    print("  - yolov10l")
    print("  - yolov10x")
    print("\nRT-DETR:")
    print("  - rtdetr-l")
    print("  - rtdetr-x")
    print("\nYOLO-World:")
    print("  - yolov8s-world")
    print("  - yolov8m-world")
    print("  - yolov8l-world")

if __name__ == "__main__":
    main()