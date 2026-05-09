import time
import argparse
import numpy as np
from pathlib import Path

from yolo_runtime import create_onnx_session, get_model_input, preprocess_image_for_model

def preprocess(image_path, input_shape):
    data, _ = preprocess_image_for_model(image_path, input_shape, letterbox=False)
    return data

def benchmark(model_path, data_dir, backend='cpu', num_images=100):
    print(f"Benchmarking {model_path} on {backend}...")

    try:
        session = create_onnx_session(model_path, backend=backend)
    except Exception as e:
        print(f"Failed to create session with {backend}: {e}")
        return
    active_providers = session.get_providers()
    print(f"Active Providers: {active_providers}")
    if backend == 'qnn':
        print("Note: ONNX Runtime may assign shape/bookkeeping nodes to CPU; this is expected when QNNExecutionProvider is active.")

    input_name, input_shape = get_model_input(session)

    image_paths = list(Path(data_dir).glob('*.jpg'))[:num_images]
    if not image_paths:
        print("No images found for benchmarking.")
        return

    # Warmup
    print("Warming up...")
    dummy_input = np.zeros(input_shape, dtype=np.float32)
    for _ in range(5):
        session.run(None, {input_name: dummy_input})

    print(f"Running inference on {len(image_paths)} images...")
    start_time = time.time()
    
    for img_path in image_paths:
        img_data = preprocess(img_path, input_shape)
        session.run(None, {input_name: img_data})

    end_time = time.time()
    total_time = end_time - start_time
    avg_latency = (total_time / len(image_paths)) * 1000 # ms
    fps = len(image_paths) / total_time

    print(f"Results for {backend}:")
    print(f"  Total Time: {total_time:.4f}s")
    print(f"  Avg Latency: {avg_latency:.2f}ms")
    print(f"  Throughput: {fps:.2f} FPS")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, help='Path to ONNX model')
    parser.add_argument('--data_dir', type=str, default='datasets/coco128/images/train2017')
    parser.add_argument('--backend', type=str, default='qnn', choices=['cpu', 'qnn'])
    args = parser.parse_args()

    benchmark(args.model, args.data_dir, args.backend)
