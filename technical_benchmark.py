import time
import argparse
import numpy as np
import onnxruntime as ort
from pathlib import Path
from PIL import Image

from qnn_provider import create_qnn_session_options

def preprocess(image_path, input_shape):
    h, w = input_shape[2], input_shape[3]
    with Image.open(image_path) as image:
        img = np.asarray(image.convert('RGB').resize((w, h)), dtype=np.float32) / 255.0
    img = img.transpose(2, 0, 1)
    img = np.expand_dims(img, axis=0)
    return img

def benchmark(model_path, data_dir, backend='cpu', num_images=100):
    print(f"Benchmarking {model_path} on {backend}...")

    try:
        providers = None
        session_options = None
        if backend == 'qnn':
            session_options = create_qnn_session_options()
        else:
            providers = ['CPUExecutionProvider']

        session = ort.InferenceSession(model_path, sess_options=session_options, providers=providers)
    except Exception as e:
        print(f"Failed to create session with {backend}: {e}")
        return

    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    # Handle dynamic batch if present, usually [1, 3, 640, 640]
    if isinstance(input_shape[0], str): input_shape[0] = 1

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
