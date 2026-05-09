from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from qnn_provider import create_qnn_session_options


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


@dataclass(frozen=True)
class PreprocessMeta:
    original_size: tuple[int, int]
    input_size: tuple[int, int]
    scale: float
    pad: tuple[float, float]
    letterboxed: bool


def create_onnx_session(model_path, backend='qnn'):
    model_path = str(model_path)
    if backend == 'qnn':
        session = ort.InferenceSession(model_path, sess_options=create_qnn_session_options())
        if 'QNNExecutionProvider' not in session.get_providers():
            raise RuntimeError('QNNExecutionProvider was not active for the inference session')
        return session

    if backend == 'cpu':
        return ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])

    raise ValueError(f"Unsupported backend '{backend}'. Expected 'qnn' or 'cpu'.")


def get_model_input(session):
    model_input = session.get_inputs()[0]
    input_shape = list(model_input.shape)
    if isinstance(input_shape[0], str):
        input_shape[0] = 1
    return model_input.name, input_shape


def load_image_rgb(image_or_path):
    if isinstance(image_or_path, Image.Image):
        return ImageOps.exif_transpose(image_or_path).convert('RGB')

    with Image.open(image_or_path) as source_image:
        return ImageOps.exif_transpose(source_image).convert('RGB')


def preprocess_image_for_model(image_or_path, input_shape, letterbox=False):
    image = load_image_rgb(image_or_path)

    input_h, input_w = int(input_shape[2]), int(input_shape[3])
    original_w, original_h = image.size

    if letterbox:
        scale = min(input_w / original_w, input_h / original_h)
        resized_w = int(round(original_w * scale))
        resized_h = int(round(original_h * scale))
        pad_x = (input_w - resized_w) / 2
        pad_y = (input_h - resized_h) / 2

        resized = image.resize((resized_w, resized_h), Image.Resampling.BILINEAR)
        canvas = Image.new('RGB', (input_w, input_h), (114, 114, 114))
        canvas.paste(resized, (int(round(pad_x - 0.1)), int(round(pad_y - 0.1))))
        model_image = canvas
        meta = PreprocessMeta(
            original_size=(original_w, original_h),
            input_size=(input_w, input_h),
            scale=scale,
            pad=(pad_x, pad_y),
            letterboxed=True,
        )
    else:
        model_image = image.resize((input_w, input_h), Image.Resampling.BILINEAR)
        meta = PreprocessMeta(
            original_size=(original_w, original_h),
            input_size=(input_w, input_h),
            scale=1.0,
            pad=(0.0, 0.0),
            letterboxed=False,
        )

    tensor = np.asarray(model_image, dtype=np.float32) / 255.0
    tensor = tensor.transpose(2, 0, 1)
    tensor = np.expand_dims(tensor, axis=0)
    return tensor, meta


def find_image_paths(source, limit=None):
    source_path = Path(source)
    if source_path.is_file():
        image_paths = [source_path] if source_path.suffix.lower() in IMAGE_EXTENSIONS else []
    elif source_path.is_dir():
        image_paths = [
            path
            for path in sorted(source_path.iterdir())
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
    else:
        image_paths = []

    if limit is not None:
        image_paths = image_paths[:limit]
    return image_paths
