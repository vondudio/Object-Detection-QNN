import time
import argparse
import numpy as np
from pathlib import Path
import sys

from yolo_runtime import create_onnx_session, get_model_input, preprocess_image_for_model

# ASCII Art for flair
def print_banner():
    print(r"""
   ___  _  __ _  __ __  _  __    ___                  
  / _ \/ |/ // |/ /| |/_/ / /   / _ \___ __ _  ___ 
 / // /    //    />  <   / /__ / // / -_)  ' \/ _ \
 \___/_/|_//_/|_/_/|_|  /____//____/\__/_/_/_/\___/
     ON SNAPDRAGON X ELITE | HEXAGON NPU
    """)

def preprocess(image_path, input_shape):
    data, _ = preprocess_image_for_model(image_path, input_shape, letterbox=False)
    return data

def run_npu_inference(model_path, data_dir, duration=20):
    print_banner()
    print(f"[INFO] Model: {model_path}")
    print(f"[INFO] Checking Execution Providers...")
    
    # Initialize Session
    try:
        session = create_onnx_session(model_path, backend='qnn')
        
        providers = session.get_providers()
        print(f"[INFO] Active Providers: {providers}")
        if 'QNNExecutionProvider' in providers:
            print(f"\033[92m[SUCCESS] QNN HTP Backend Initialized! NPU is READY.\033[0m")
        else:
            print(f"\033[93m[WARNING] QNN not found. Falling back to {providers[0]}.\033[0m")
            
    except Exception as e:
        print(f"\033[91m[ERROR] Failed to initialize QNN: {e}\033[0m")
        return

    # Data Setup
    input_name, input_shape = get_model_input(session)
    
    image_paths = list(Path(data_dir).glob('*.jpg'))
    if len(image_paths) == 0:
        print("[ERROR] No images found. Run 'download_assets.py' first.")
        return
    
    print(f"[INFO] Loaded {len(image_paths)} images for inference loop.")
    
    # Warmup
    print("[INFO] Warming up NPU...")
    dummy = np.zeros(input_shape, dtype=np.float32)
    for _ in range(10):
        session.run(None, {input_name: dummy})
        
    print(f"[INFO] Starting Stress Test for {duration} seconds...")
    print("       (Check Task Manager -> Performance -> NPU)")
    
    start_time = time.time()
    end_time = start_time + duration
    frame_count = 0
    img_idx = 0
    
    try:
        while time.time() < end_time:
            # Round-robin images
            img_path = image_paths[img_idx % len(image_paths)]
            data = preprocess(img_path, input_shape)
            
            # Inference
            session.run(None, {input_name: data})
            
            frame_count += 1
            img_idx += 1
            
            # Live Stats
            current_time = time.time()
            elapsed = current_time - start_time
            if elapsed > 0:
                fps = frame_count / elapsed
                sys.stdout.write(f"\r[RUNNING] Time: {elapsed:.1f}s | Frames: {frame_count} | FPS: {fps:.2f}  ")
                sys.stdout.flush()
                
    except KeyboardInterrupt:
        print("\n[STOPPED] User interrupted.")
        
    total_time = time.time() - start_time
    avg_fps = frame_count / total_time
    avg_latency = (total_time / frame_count) * 1000
    
    print("\n" + "="*40)
    print(f"BENCHMARK COMPLETED")
    print(f"Total Frames : {frame_count}")
    print(f"Total Time   : {total_time:.2f} s")
    print(f"Avg Throughput: {avg_fps:.2f} FPS")
    print(f"Avg Latency   : {avg_latency:.2f} ms")
    print("="*40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='yolov8s_qdq.onnx')
    parser.add_argument('--data', type=str, default='datasets/coco128/images/train2017')
    parser.add_argument('--duration', type=int, default=30, help='Duration in seconds')
    args = parser.parse_args()
    
    if not Path(args.model).exists():
        print(f"Model {args.model} not found! Please run 'quantize_yolov8.py' first.")
    else:
        run_npu_inference(args.model, args.data, args.duration)
