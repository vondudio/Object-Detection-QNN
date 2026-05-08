import argparse
from pathlib import Path

from PIL import Image

from yolo_postprocess import draw_detections, format_detection, load_class_names, postprocess_yolov8
from yolo_runtime import create_onnx_session, find_image_paths, get_model_input, preprocess_image_for_model


def detect_images(
    model_path,
    source,
    output_dir,
    backend='qnn',
    conf_threshold=0.25,
    iou_threshold=0.45,
    max_detections=100,
    limit=None,
    show=False,
):
    image_paths = find_image_paths(source, limit=limit)
    if not image_paths:
        raise FileNotFoundError(f"No supported images found at {source}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    class_names = load_class_names()
    session = create_onnx_session(model_path, backend=backend)
    input_name, input_shape = get_model_input(session)
    output_names = [output.name for output in session.get_outputs()]

    print(f"[INFO] Model: {model_path}")
    print(f"[INFO] Backend: {backend}")
    print(f"[INFO] Active Providers: {session.get_providers()}")
    print(f"[INFO] Processing {len(image_paths)} image(s)")
    print(f"[INFO] Saving annotated images to: {output_path.resolve()}")

    for image_path in image_paths:
        with Image.open(image_path) as image:
            original = image.convert('RGB')

        tensor, meta = preprocess_image_for_model(original, input_shape, letterbox=True)
        outputs = session.run(output_names, {input_name: tensor})
        detections = postprocess_yolov8(
            outputs[0],
            meta,
            class_names,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
        )

        annotated = draw_detections(original, detections)
        annotated_path = output_path / f"{image_path.stem}_detected.jpg"
        annotated.save(annotated_path, quality=95)

        print(f"\n{image_path.name}: {len(detections)} detection(s)")
        for detection in detections:
            print(f"  - {format_detection(detection)}")
        print(f"  saved: {annotated_path}")

        if show:
            annotated.show(title=f"Detections: {image_path.name}")


def main():
    parser = argparse.ArgumentParser(description='Run YOLOv8 object detection on images and save annotated outputs.')
    parser.add_argument('--model', type=str, default='yolov8s.onnx', help='Path to ONNX model')
    parser.add_argument(
        '--source',
        type=str,
        default='datasets\\coco128\\images\\train2017',
        help='Image file or directory of images',
    )
    parser.add_argument('--output', type=str, default='outputs\\detections', help='Directory for annotated images')
    parser.add_argument('--backend', type=str, default='qnn', choices=['qnn', 'cpu'], help='Execution backend')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='NMS IoU threshold')
    parser.add_argument('--max-det', type=int, default=100, help='Maximum detections per image')
    parser.add_argument('--limit', type=int, default=None, help='Limit number of images when source is a directory')
    parser.add_argument('--show', action='store_true', help='Open annotated images with the default image viewer')
    args = parser.parse_args()

    if not Path(args.model).exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    detect_images(
        model_path=args.model,
        source=args.source,
        output_dir=args.output,
        backend=args.backend,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        max_detections=args.max_det,
        limit=args.limit,
        show=args.show,
    )


if __name__ == '__main__':
    main()
