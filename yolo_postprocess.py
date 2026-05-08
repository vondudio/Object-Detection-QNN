from dataclasses import dataclass
import re

import numpy as np
from PIL import ImageDraw, ImageFont


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    box: tuple[float, float, float, float]


def load_class_names(path='data_config.yaml'):
    names = {}
    pattern = re.compile(r'^\s*(\d+):\s*(.+?)\s*$')
    with open(path, 'r', encoding='utf-8') as config_file:
        for line in config_file:
            match = pattern.match(line)
            if match:
                names[int(match.group(1))] = match.group(2)
    if not names:
        raise ValueError(f"No class names found in {path}")
    return names


def postprocess_yolov8(output, meta, class_names, conf_threshold=0.25, iou_threshold=0.45, max_detections=100):
    predictions = np.squeeze(output)
    if predictions.ndim != 2:
        raise ValueError(f"Expected a 2D YOLO output after squeeze, got shape {predictions.shape}")

    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T

    if predictions.shape[1] < 5:
        raise ValueError(f"Expected boxes plus class scores, got shape {predictions.shape}")

    boxes_xywh = predictions[:, :4]
    class_scores = predictions[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(class_scores.shape[0]), class_ids]

    keep = confidences >= conf_threshold
    boxes_xywh = boxes_xywh[keep]
    class_ids = class_ids[keep]
    confidences = confidences[keep]

    if boxes_xywh.size == 0:
        return []

    boxes = _xywh_to_xyxy(boxes_xywh)
    boxes = _scale_boxes_to_original(boxes, meta)

    keep_indices = []
    for class_id in np.unique(class_ids):
        class_indices = np.where(class_ids == class_id)[0]
        class_keep = _nms(boxes[class_indices], confidences[class_indices], iou_threshold)
        keep_indices.extend(class_indices[class_keep].tolist())

    keep_indices = sorted(keep_indices, key=lambda idx: float(confidences[idx]), reverse=True)[:max_detections]

    return [
        Detection(
            class_id=int(class_ids[idx]),
            label=class_names.get(int(class_ids[idx]), f"class_{int(class_ids[idx])}"),
            confidence=float(confidences[idx]),
            box=tuple(float(value) for value in boxes[idx]),
        )
        for idx in keep_indices
    ]


def draw_detections(image, detections):
    annotated = image.convert('RGB').copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()

    for detection in detections:
        x1, y1, x2, y2 = detection.box
        color = _color_for_class(detection.class_id)
        label = f"{detection.label} {detection.confidence:.2f}"

        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        text_box = draw.textbbox((x1, y1), label, font=font)
        text_w = text_box[2] - text_box[0]
        text_h = text_box[3] - text_box[1]
        label_y = max(0, y1 - text_h - 4)
        draw.rectangle((x1, label_y, x1 + text_w + 6, label_y + text_h + 4), fill=color)
        draw.text((x1 + 3, label_y + 2), label, fill=(255, 255, 255), font=font)

    return annotated


def format_detection(detection):
    x1, y1, x2, y2 = detection.box
    return (
        f"{detection.label} {detection.confidence:.2f} "
        f"box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})"
    )


def _xywh_to_xyxy(boxes):
    converted = np.empty_like(boxes)
    converted[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    converted[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    converted[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    converted[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return converted


def _scale_boxes_to_original(boxes, meta):
    boxes = boxes.copy()
    original_w, original_h = meta.original_size
    input_w, input_h = meta.input_size

    if meta.letterboxed:
        pad_x, pad_y = meta.pad
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / meta.scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / meta.scale
    else:
        boxes[:, [0, 2]] *= original_w / input_w
        boxes[:, [1, 3]] *= original_h / input_h

    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, original_w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, original_h)
    return boxes


def _nms(boxes, scores, iou_threshold):
    order = np.argsort(scores)[::-1]
    keep = []

    while order.size > 0:
        current = order[0]
        keep.append(current)
        if order.size == 1:
            break

        ious = _box_iou(boxes[current], boxes[order[1:]])
        order = order[1:][ious <= iou_threshold]

    return np.array(keep, dtype=np.int64)


def _box_iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    box_area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    boxes_area = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    union = box_area + boxes_area - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def _color_for_class(class_id):
    return (
        int((37 * class_id + 53) % 255),
        int((17 * class_id + 97) % 255),
        int((29 * class_id + 193) % 255),
    )
