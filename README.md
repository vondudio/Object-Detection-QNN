# ⚡ Object Detection on Snapdragon X Elite (NPU)

Run **YOLOv8** object detection on the Windows ARM Hexagon NPU using ONNX Runtime QNN Execution Provider. The repo includes both a high-FPS NPU performance loop and real detection demos that draw object labels, confidence scores, and bounding boxes.

![NPU Ready](https://img.shields.io/badge/NPU-Ready-green) ![Platform](https://img.shields.io/badge/Platform-Snapdragon_X_Elite-blue) ![Model](https://img.shields.io/badge/Model-YOLOv8_INT8-orange)

## 📋 Prerequisites

- **Device**: Surface Laptop 7 / Surface Pro 11 / Any generic **Snapdragon X Elite** device.
- **OS**: Windows 11 on Arm.
- **Drivers**: Ensure you have the latest Qualcomm NPU drivers (Windows Update usually handles this).
- **Python**: Python 3.10+ (ARM64 Native).

## 🌟 For Beginners (The Easiest Way)

If you are new to command line:
1.  **Clone/Download** this repository.
2.  Open PowerShell in the repository folder and download the sample images:
    ```powershell
    python download_assets.py
    ```
3.  Double-click **`run.bat`**.
    - It installs/verifies the runtime libraries (`onnxruntime-qnn`, `numpy`, `pillow`).
    - It launches the NPU performance visualizer.
4.  Open **Task Manager** (`Ctrl+Shift+Esc`), go to **Performance** -> **NPU** to see the magic!

## 🚀 Manual Quick Start (For Developers)

1. **Install Dependencies**
   ```powershell
   pip install -r requirements.txt
   ```
   The default runtime install is intentionally lightweight: it does **not** install PyTorch, Ultralytics, or OpenCV. The included `yolov8s_qdq.onnx` model is already exported and quantized.

2. **Download Sample Images**
   ```powershell
   python download_assets.py
   ```
   This downloads COCO128 images to `datasets\coco128\images\train2017`.

3. **Run the NPU Performance Test**
   The script runs a sustained inference visualizer so you can check Task Manager.
   ```powershell
   python npu_realtime_inference.py --duration 30
   ```
   **Expected Output:**
   ```text
   [SUCCESS] QNN HTP Backend Initialized! NPU is READY.
   [RUNNING] Time: 10.0s | Frames: 512 | FPS: 51.20
   ```
   Open **Task Manager** -> **Performance** -> **NPU** to see the compute graph active!

4. **Run a Focused Benchmark**
   ```powershell
   python technical_benchmark.py --model yolov8s_qdq.onnx --backend qnn
   ```

   To compare against CPU:
   ```powershell
   python technical_benchmark.py --model yolov8s_qdq.onnx --backend cpu
   ```

5. **See Real Detection Output**
   ```powershell
   python detect_images.py --source datasets\coco128\images\train2017 --output outputs\detections --backend qnn --limit 5
   ```

   Annotated images are written under `outputs\detections`, which is ignored by git.

## 🧠 Which Model Should I Use?

| Model | Use it for | Notes |
| :--- | :--- | :--- |
| `yolov8s_qdq.onnx` | NPU smoke/performance loop and benchmark | INT8 QDQ model optimized for the QNN performance demo. This is the default for `npu_realtime_inference.py` and `technical_benchmark.py`. |
| `yolov8s.onnx` | Real detection output with labels, scores, and boxes | FP32 ONNX model used by `detect_images.py` and `detect_camera.py` because it preserves usable class-score output for post-processing. |

If you only want to confirm the NPU is active, use `yolov8s_qdq.onnx`. If you want to see detected objects drawn on images or camera frames, use `yolov8s.onnx`.

## 🧾 Command Reference

This repo has two no-argument convenience commands and five Python CLIs with switches.

### `run.bat`

One-click Windows launcher. It has no command-line switches.

```powershell
.\run.bat
```

It checks Python, installs/verifies `requirements.txt`, and runs:

```powershell
python npu_realtime_inference.py --duration 30
```

### `download_assets.py`

Downloads and extracts COCO128 sample/calibration images. It has no command-line switches.

```powershell
python download_assets.py
```

Output path:

```text
datasets\coco128
```

### `npu_realtime_inference.py`

Runs the sustained QNN/NPU smoke and performance loop. This script always uses QNN with CPU fallback.

```powershell
python npu_realtime_inference.py [--model MODEL] [--data DATA] [--duration DURATION]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `-h`, `--help` | n/a | Show help text and exit. |
| `--model MODEL` | `yolov8s_qdq.onnx` | ONNX model path. Use the QDQ model for the high-FPS NPU performance loop. |
| `--data DATA` | `datasets\coco128\images\train2017` | Directory containing `.jpg` images for the round-robin inference loop. |
| `--duration DURATION` | `30` | Run duration in seconds. |

Example:

```powershell
python npu_realtime_inference.py --model yolov8s_qdq.onnx --data datasets\coco128\images\train2017 --duration 30
```

### `technical_benchmark.py`

Runs a focused image throughput/latency benchmark.

```powershell
python technical_benchmark.py --model MODEL [--data_dir DATA_DIR] [--backend {cpu,qnn}]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `-h`, `--help` | n/a | Show help text and exit. |
| `--model MODEL` | required | ONNX model path. Use `yolov8s_qdq.onnx` for QNN performance benchmarking. |
| `--data_dir DATA_DIR` | `datasets\coco128\images\train2017` | Directory containing `.jpg` benchmark images. |
| `--backend {cpu,qnn}` | `qnn` | Execution backend. Use `qnn` for Snapdragon NPU or `cpu` for comparison. |

Example:

```powershell
python technical_benchmark.py --model yolov8s_qdq.onnx --data_dir datasets\coco128\images\train2017 --backend qnn
```

### `detect_images.py`

Runs real object detection on one image or a directory and saves annotated images. EXIF orientation is applied before annotation so saved outputs match the source image's visible orientation.

```powershell
python detect_images.py [--model MODEL] [--source SOURCE] [--output OUTPUT] [--backend {qnn,cpu}] [--conf CONF] [--iou IOU] [--max-det MAX_DET] [--limit LIMIT] [--show]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `-h`, `--help` | n/a | Show help text and exit. |
| `--model MODEL` | `yolov8s.onnx` | ONNX model path. Use `yolov8s.onnx` for real labels/scores/boxes. |
| `--source SOURCE` | `datasets\coco128\images\train2017` | Image file or directory of images. Supported extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`. |
| `--output OUTPUT` | `outputs\detections` | Directory where annotated images are saved. The directory is created if it does not exist. |
| `--backend {qnn,cpu}` | `qnn` | Execution backend. Use `qnn` for Snapdragon NPU acceleration or `cpu` for debugging. |
| `--conf CONF` | `0.25` | Detection confidence threshold. Lower values show more detections and more false positives. |
| `--iou IOU` | `0.45` | Non-maximum suppression IoU threshold for removing overlapping boxes. |
| `--max-det MAX_DET` | `100` | Maximum detections kept per image after filtering and NMS. |
| `--limit LIMIT` | unlimited | Limit the number of images processed when `--source` is a directory. |
| `--show` | off | Open annotated images with the default image viewer after saving. |

Example:

```powershell
python detect_images.py --source datasets\coco128\images\train2017 --output outputs\detections --backend qnn --limit 5
```

### `detect_camera.py`

Runs real object detection on frames from a Windows DirectShow camera. Saved frames are normalized to the camera frame's square-pixel display aspect ratio before detection boxes are drawn. Requires the optional camera dependencies:

```powershell
pip install -r requirements-camera.txt
```

```powershell
python detect_camera.py [--model MODEL] [--camera CAMERA] [--list-devices] [--output OUTPUT] [--backend {qnn,cpu}] [--conf CONF] [--iou IOU] [--max-det MAX_DET] [--duration DURATION] [--max-frames MAX_FRAMES] [--save-every SAVE_EVERY] [--width WIDTH] [--height HEIGHT] [--fps FPS] [--pixel-format PIXEL_FORMAT]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `-h`, `--help` | n/a | Show help text and exit. |
| `--model MODEL` | `yolov8s.onnx` | ONNX model path. Use `yolov8s.onnx` for real labels/scores/boxes; `yolov8s_qdq.onnx` is primarily for the FPS performance loop. |
| `--camera CAMERA` | `Integrated Camera` | DirectShow camera name. The script automatically prepends `video=` unless you already include it. |
| `--list-devices` | off | Print DirectShow and Windows camera device names, then exit without running inference. |
| `--output OUTPUT` | `outputs\camera` | Directory where annotated camera frames are saved. The directory is created if it does not exist. |
| `--backend {qnn,cpu}` | `qnn` | Execution backend. Use `qnn` for Snapdragon NPU acceleration or `cpu` for debugging. |
| `--conf CONF` | `0.25` | Detection confidence threshold. Lower values show more detections and more false positives. |
| `--iou IOU` | `0.45` | Non-maximum suppression IoU threshold for removing overlapping boxes. |
| `--max-det MAX_DET` | `100` | Maximum detections kept per frame after filtering and NMS. |
| `--duration DURATION` | unlimited | Stop after this many seconds. Can be combined with `--max-frames`; whichever limit is reached first stops the run. |
| `--max-frames MAX_FRAMES` | unlimited | Stop after processing this many frames. Useful for smoke tests. |
| `--save-every SAVE_EVERY` | `15` | Save every Nth annotated frame. Use `0` to disable frame saving while still printing live stats. |
| `--width WIDTH` | camera default | Requested DirectShow capture width. Use together with `--height`. |
| `--height HEIGHT` | camera default | Requested DirectShow capture height. Use together with `--width`. |
| `--fps FPS` | camera default | Requested DirectShow frame rate. |
| `--pixel-format PIXEL_FORMAT` | camera default | Requested DirectShow pixel format, such as `nv12` or `yuyv422`. |

Example:

```powershell
python detect_camera.py --camera "Surface Camera Front" --backend cpu --max-frames 1 --save-every 1 --output outputs\camera_test --width 640 --height 480 --fps 30 --pixel-format nv12
```

### `quantize_yolov8.py`

Exports a YOLO `.pt` model to ONNX when needed, then creates an INT8 QDQ ONNX model for the QNN performance path. Install optional export/quantization dependencies before using this script:

```powershell
pip install -r requirements-quantize.txt
```

```powershell
python quantize_yolov8.py [--model MODEL] [--data_dir DATA_DIR]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `-h`, `--help` | n/a | Show help text and exit after optional dependencies are installed. |
| `--model MODEL` | `yolov8s.pt` | YOLO model name/path or ONNX model path. If a `.pt` file is provided, Ultralytics exports it to ONNX first. If a `.onnx` file is provided, the script quantizes it directly. |
| `--data_dir DATA_DIR` | `datasets\coco128\images\train2017` | Directory of calibration `.jpg` images used by ONNX Runtime static quantization. |

Examples:

```powershell
python quantize_yolov8.py --model yolov8s.pt --data_dir datasets\coco128\images\train2017
python quantize_yolov8.py --model yolov8s.onnx --data_dir datasets\coco128\images\train2017
```

## 🖼️ Real Detection Output on Images

Use `detect_images.py` when you want visible object detections instead of only FPS. It accepts a single image or a directory, prints detected objects to the console, and saves annotated images.

```powershell
python detect_images.py --source datasets\coco128\images\train2017 --output outputs\detections --backend qnn --limit 5
```

Example output:

```text
000000000009.jpg: 9 detection(s)
  - bowl 0.92 box=(310,0,630,240)
  - broccoli 0.90 box=(258,231,570,475)
  saved: outputs\detections\000000000009_detected.jpg
```

The image detection demo defaults to `yolov8s.onnx` because it preserves class scores for post-processing. The `yolov8s_qdq.onnx` artifact remains the default for the high-throughput NPU performance loop.

This path was validated on COCO128 with both CPU and QNN backends. For example, `000000000009.jpg` produces detections such as `bowl`, `broccoli`, and `orange`, and the saved annotations keep boxes within the source image bounds.

Useful options:

```powershell
python detect_images.py --source path\to\image.jpg --conf 0.25 --iou 0.45 --max-det 100
python detect_images.py --source datasets\coco128\images\train2017 --backend cpu --limit 1
```

## 📷 Optional Device Camera Detection

Camera capture is optional and more device-dependent than image-file detection, so the default install stays lightweight on Windows ARM64. Install the camera extra only if you want live camera frames:

```powershell
pip install -r requirements-camera.txt
```

List DirectShow camera devices:

```powershell
python detect_camera.py --list-devices
```

Run detection on a camera for 10 seconds and save every 5th annotated frame:

```powershell
python detect_camera.py --camera "Integrated Camera" --duration 10 --save-every 5 --output outputs\camera --width 640 --height 480 --fps 30
```

If your device name is different, pass the name shown by `--list-devices`, for example:

```powershell
python detect_camera.py --camera "Surface Camera Front" --duration 10
```

Camera validation status: PyAV installs on Windows ARM64 and `--list-devices` can report the Surface camera. On some devices, DirectShow may still return an I/O error when reading frames; if that happens, check camera privacy settings, close other camera apps, and try an explicit mode such as `--width 640 --height 480 --fps 30 --pixel-format nv12`.

## 🛠️ How It Works

This project performs the following pipeline to unlock NPU performance:

1.  **Export**: YOLOv8 PyTorch model -> ONNX (Float32).
2.  **Quantize**: ONNX -> **INT8 QDQ ONNX** (using `quantize_yolov8.py` with COCO128 calibration data).
3.  **Inference**: Uses `onnxruntime-qnn` with the `QnnHtp.dll` backend for hardware acceleration.
    *   **CPU**: ~2 FPS (Slow)
    *   **NPU**: ~50-65 FPS (Real-time)
4.  **Detection output**: `detect_images.py` and `detect_camera.py` decode YOLOv8 `[1, 84, 8400]` outputs, apply confidence filtering and NMS, then draw labels, scores, and boxes with Pillow.

`onnxruntime-qnn` 2.x ships QNN as a plugin execution provider. The helper in `qnn_provider.py` registers that plugin, selects the reported Snapdragon NPU device, and binds the session with `SessionOptions.add_provider_for_devices(...)`. This avoids silently falling back to CPU when `QNNExecutionProvider` is not registered through the newer ONNX Runtime device API.

## 🔁 Optional: Recreate the Quantized Model

The included `yolov8s_qdq.onnx` model is ready to run, so the default demo does not install PyTorch or Ultralytics. If you want to regenerate the quantized model from a YOLO `.pt` file or ONNX export, install the optional export/quantization dependencies first:

```powershell
pip install -r requirements-quantize.txt
python quantize_yolov8.py --model yolov8s.pt --data_dir datasets\coco128\images\train2017
```

## 📂 Project Structure

| File | Description |
| :--- | :--- |
| `npu_realtime_inference.py` | Visual performance script for NPU usage verification |
| `technical_benchmark.py` | Professional benchmark for latency/throughput measurement |
| `detect_images.py` | Runs object detection on images and saves annotated outputs |
| `detect_camera.py` | Optional PyAV camera detection demo |
| `yolo_runtime.py` | Shared ONNX session setup and image preprocessing helpers |
| `yolo_postprocess.py` | YOLOv8 output decoding, NMS, and annotation drawing |
| `qnn_provider.py` | Registers the ONNX Runtime QNN plugin and selects the NPU device |
| `quantize_yolov8.py` | Script to re-generate the quantized model locally |
| `download_assets.py` | Downloads COCO128 calibration dataset |
| `requirements-camera.txt` | Optional PyAV dependency for the camera demo |
| `requirements-quantize.txt` | Optional Ultralytics/ONNX dependencies for model regeneration |
| `yolov8s.onnx` | FP32 ONNX model used by the detection output demos |
| `yolov8s_qdq.onnx` | Pre-quantized INT8 model (Ready to run) |
| `data_config.yaml` | Dataset configuration for YOLO validation |

## 🐛 Troubleshooting

**"QNN execution provider not found"**
- Ensure `onnxruntime-qnn` is installed and avoid conflicting packages such as `onnxruntime-gpu`.
- `pip uninstall onnxruntime-gpu`
- `pip install --force-reinstall -r requirements.txt`
- The scripts should print `Active Providers: ['QNNExecutionProvider', 'CPUExecutionProvider']` when QNN initializes correctly.

**Low FPS (~2-3 FPS)**
- This means the NPU failed to initialize and it fell back to CPU. Check the console output for warnings.
- Ensure the installed `onnxruntime-qnn` package contains `QnnHtp.dll`; the scripts load it from the package automatically.

**`Some nodes were not assigned to the preferred execution providers`**
- This ONNX Runtime warning is expected when using QNN with CPU fallback. ORT may intentionally keep shape or bookkeeping nodes on CPU for performance or compatibility.
- It is not an NPU failure if the script prints `Active Providers: ['QNNExecutionProvider', 'CPUExecutionProvider']` and performance is in the expected NPU range.

**No detections are shown**
- Use the default detection model, `yolov8s.onnx`, or lower the threshold with `--conf 0.10`.
- The performance model, `yolov8s_qdq.onnx`, is optimized for the FPS loop and may not produce usable class-score output for post-processing.

**Saved image output is rotated**
- `detect_images.py` applies EXIF orientation before preprocessing, drawing boxes, and saving output images. This keeps phone/camera JPEGs in the same visible orientation as the source image.
- If an image was physically saved sideways without EXIF orientation metadata, rotate it before running detection or save a corrected copy from an image viewer.

**Camera dependency is missing**
- Install the optional camera extra: `pip install -r requirements-camera.txt`.
- This uses PyAV instead of OpenCV because OpenCV wheels are not reliably available for Windows ARM64.

**Camera does not open**
- Run `python detect_camera.py --list-devices` and pass the exact DirectShow camera name with `--camera`.
- If the camera opens but does not stream, try an explicit mode such as `--width 640 --height 480 --fps 30 --pixel-format nv12`.
- Check Windows camera privacy permissions if the device is listed but cannot be opened.

**Camera output looks stretched**
- `detect_camera.py` corrects non-square camera pixel aspect ratios before saving annotated frames. The script prints the source frame size and saved/display size for the first frame.
- If the camera still chooses an unexpected shape, request an explicit mode such as `--width 1280 --height 720 --fps 30` or `--width 640 --height 480 --fps 30`.

**`ultralytics` install fails**
- `ultralytics` is not required for the default demo. Use `pip install -r requirements.txt` to run the included ONNX model.
- Only install `requirements-quantize.txt` if you need to recreate the quantized model from a YOLO/PyTorch model.

**`DSP_INFO UNSUPPORTED_KEY` messages**
- These are QNN backend logs during graph preparation. They are not the CPU fallback warning.


https://github.com/user-attachments/assets/b14b2a68-00e0-45aa-a753-e13b5d37b89f
