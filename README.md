# リアルタイム物体検出システム

PyTorch、OpenCV、SOTA物体検出モデルを使用したリアルタイム物体検出システムです。

## 特徴

- **30fps リアルタイム検出**: Webカメラからの映像をリアルタイムで処理
- **SOTA モデル対応**: YOLOv8/v10、RT-DETR、YOLO-Worldなど最新モデルをサポート
- **GPU 加速**: CUDA対応によるGPU加速処理
- **リアルタイム カウンティング**: 特定クラスの物体数をリアルタイム表示
- **モジュラー設計**: 柔軟なモデル選択と設定変更
- **FPS 表示**: リアルタイムフレームレート監視

## サポートモデル

### YOLO シリーズ
- YOLOv8: `yolov8n`, `yolov8s`, `yolov8m`, `yolov8l`, `yolov8x`
- YOLOv10: `yolov10n`, `yolov10s`, `yolov10m`, `yolov10l`, `yolov10x`

### RT-DETR
- `rtdetr-l`, `rtdetr-x`

### YOLO-World
- `yolov8s-world`, `yolov8m-world`, `yolov8l-world`

## セットアップ

### 1. 依存関係のインストール

```bash
# 仮想環境の作成（推奨）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# または
venv\\Scripts\\activate  # Windows

# 依存パッケージのインストール
pip install -r requirements.txt
```

### 2. GPU サポート（オプション）

NVIDIA GPU を使用する場合は、CUDA対応のPyTorchをインストール：

```bash
# CUDA 11.8の場合
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1の場合
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## 使用方法

### 基本実行

```bash
python main.py
```

### コマンドライン オプション

```bash
# モデル指定
python main.py --model-type yolo --model-name yolov8n

# GPU/CPU指定
python main.py --device cuda
python main.py --device cpu

# 信頼度閾値の設定
python main.py --confidence 0.7

# 特定クラスのみ検出
python main.py --target-classes person car bicycle

# カメラID指定
python main.py --camera 1

# 利用可能なモデル一覧
python main.py --list-models
```

### 設定ファイル使用

設定ファイル（JSON）を使用して詳細設定：

```bash
python main.py --config detection_config.json
```

設定ファイル例（`detection_config.json`）：

```json
{
  "model_type": "yolo",
  "model_name": "yolov8s",
  "device": "auto",
  "confidence_threshold": 0.5,
  "camera_id": 0,
  "target_fps": 30.0,
  "target_classes": [
    "person",
    "car",
    "bicycle",
    "motorbike",
    "bus",
    "truck"
  ],
  "frame_width": 640,
  "frame_height": 480
}
```

## パフォーマンス最適化

### モデル選択指針

| モデル | 速度 | 精度 | 推奨用途 |
|--------|------|------|----------|
| yolov8n | 最高 | 低 | リアルタイム重視 |
| yolov8s | 高 | 中 | バランス |
| yolov8m | 中 | 高 | 精度重視 |
| yolov8l/x | 低 | 最高 | 最高精度 |
| yolov10系 | 改善 | 改善 | 最新技術 |
| rtdetr | 中 | 高 | Transformer系 |

### 最適化のヒント

1. **軽量モデル使用**: `yolov8n` や `yolov10n` で30fps達成
2. **GPU使用**: CUDA対応GPU使用で大幅な速度向上
3. **解像度調整**: 低解像度で処理速度向上
4. **信頼度閾値**: 高い閾値で処理負荷軽減

## システム要件

### 最小要件
- Python 3.8+
- RAM: 4GB以上
- CPU: Intel i5 / AMD Ryzen 5 相当

### 推奨要件
- Python 3.9+
- RAM: 8GB以上
- GPU: NVIDIA GTX 1060 / RTX 3060 以上
- VRAM: 6GB以上

## トラブルシューティング

### よくある問題

1. **カメラが開けない**
   ```bash
   # カメラIDを変更
   python main.py --camera 1
   ```

2. **CUDA エラー**
   ```bash
   # CPUモードで実行
   python main.py --device cpu
   ```

3. **メモリ不足**
   ```bash
   # 軽量モデル使用
   python main.py --model-name yolov8n
   ```

4. **低FPS**
   - より軽量なモデルを選択
   - GPUを使用
   - 解像度を下げる
   - 検出対象クラスを限定

### ログとデバッグ

```bash
# 詳細ログ出力
PYTHONPATH=. python main.py --model-type yolo --model-name yolov8n
```

## 操作方法

- **終了**: `q` キーを押す
- **ウィンドウ**: 検出結果をリアルタイム表示
- **情報表示**: 
  - 左上: FPS
  - 左下: 検出オブジェクト数

## ファイル構成

```
objectdet/
├── main.py              # メインアプリケーション
├── detector.py          # 検出システム基底クラス
├── models.py            # モデル実装
├── config.py            # 設定管理
├── requirements.txt     # 依存パッケージ
├── setup.py            # パッケージ設定
├── detection_config.json # デフォルト設定
└── README.md           # このファイル
```

## ライセンス

MIT License

## 開発者向け

### カスタムモデル追加

新しいモデルを追加する場合は、`models.py` に新しいDetectorクラスを作成：

```python
class CustomDetector(ObjectDetector):
    def load_model(self):
        # モデルロード処理
        pass
    
    def predict(self, image: np.ndarray) -> DetectionResult:
        # 推論処理
        pass
```

### 設定のカスタマイズ

`config.py` の `DetectionConfig` クラスを拡張して新しい設定項目を追加可能。

## 参考資料

- [Ultralytics YOLO](https://docs.ultralytics.com/)
- [PyTorch](https://pytorch.org/)
- [OpenCV](https://opencv.org/)