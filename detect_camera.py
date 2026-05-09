import argparse
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from yolo_postprocess import draw_detections, load_class_names, postprocess_yolov8
from yolo_runtime import create_onnx_session, get_model_input, preprocess_image_for_model


def import_av():
    try:
        import av
    except ImportError as exc:
        raise RuntimeError(
            "Camera detection requires the optional PyAV dependency. "
            "Install it with: pip install -r requirements-camera.txt"
        ) from exc
    return av


def normalize_camera_name(camera):
    camera = str(camera)
    if camera.lower().startswith('video='):
        return camera
    return f"video={camera}"


def list_devices():
    av = import_av()
    print("[INFO] DirectShow device list follows. If nothing appears, try a specific camera name.")
    previous_level = av.logging.get_level()
    av.logging.set_level(av.logging.INFO)
    try:
        with av.logging.Capture() as logs:
            try:
                av.open('dummy', format='dshow', options={'list_devices': 'true'})
            except Exception:
                pass
        directshow_output = ''.join(str(item[2]) for item in logs)
        for line in directshow_output.splitlines():
            if line.strip():
                print(f"       {line.strip()}")
    except Exception:
        print("[INFO] Use one of the listed video device names with --camera, for example:")
        print('       python detect_camera.py --camera "Integrated Camera"')
    finally:
        av.logging.set_level(previous_level)

    if sys.platform == 'win32':
        result = subprocess.run(
            [
                'powershell',
                '-NoProfile',
                '-Command',
                'Get-PnpDevice -Class Camera -Status OK | Select-Object -ExpandProperty FriendlyName',
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        camera_names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if camera_names:
            print("[INFO] Windows camera device names:")
            for camera_name in camera_names:
                print(f"       {camera_name}")


def detect_camera(
    model_path,
    camera,
    output_dir,
    backend='qnn',
    conf_threshold=0.25,
    iou_threshold=0.45,
    max_detections=100,
    duration=None,
    max_frames=None,
    save_every=15,
    width=None,
    height=None,
    fps=None,
    pixel_format=None,
):
    av = import_av()
    camera_name = normalize_camera_name(camera)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    class_names = load_class_names()
    session = create_onnx_session(model_path, backend=backend)
    input_name, input_shape = get_model_input(session)
    output_names = [output.name for output in session.get_outputs()]

    options = {}
    if width and height:
        options['video_size'] = f"{width}x{height}"
    if fps:
        options['framerate'] = str(fps)
    if pixel_format:
        options['pixel_format'] = pixel_format

    print(f"[INFO] Model: {model_path}")
    print(f"[INFO] Backend: {backend}")
    print(f"[INFO] Active Providers: {session.get_providers()}")
    print(f"[INFO] Camera: {camera_name}")
    print(f"[INFO] Saving annotated frames to: {output_path.resolve()}")
    print("[INFO] Press Ctrl+C to stop.")

    processed_frames = 0
    saved_frames = 0
    start_time = time.time()

    try:
        try:
            container = av.open(camera_name, format='dshow', options=options)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to open camera '{camera_name}'. Run 'python detect_camera.py --list-devices', "
                "use the exact DirectShow video device name, and check Windows camera privacy permissions."
            ) from exc

        with container:
            for frame in container.decode(video=0):
                elapsed = time.time() - start_time
                if duration is not None and elapsed >= duration:
                    break
                if max_frames is not None and processed_frames >= max_frames:
                    break

                image = frame_to_display_image(frame)
                if processed_frames == 0:
                    print(_format_frame_geometry(frame, image))
                tensor, meta = preprocess_image_for_model(image, input_shape, letterbox=True)
                outputs = session.run(output_names, {input_name: tensor})
                detections = postprocess_yolov8(
                    outputs[0],
                    meta,
                    class_names,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    max_detections=max_detections,
                )

                processed_frames += 1
                fps_value = processed_frames / max(time.time() - start_time, 1e-6)
                annotated = draw_detections(image, detections)
                _draw_status(annotated, fps_value, len(detections))

                if save_every > 0 and processed_frames % save_every == 0:
                    saved_frames += 1
                    annotated.save(output_path / f"camera_frame_{processed_frames:06d}.jpg", quality=95)

                sys.stdout.write(
                    f"\r[RUNNING] Frames: {processed_frames} | Detections: {len(detections)} | FPS: {fps_value:.2f}  "
                )
                sys.stdout.flush()
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Failed while reading camera '{camera_name}'. Check that no other app is using the camera "
            "and that Windows camera privacy permissions allow desktop apps."
        ) from exc
    except KeyboardInterrupt:
        print("\n[STOPPED] User interrupted.")

    print()
    print(f"[DONE] Processed frames: {processed_frames}")
    print(f"[DONE] Saved frames: {saved_frames}")


def _draw_status(image, fps_value, detection_count):
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    text = f"FPS {fps_value:.1f} | Detections {detection_count}"
    text_box = draw.textbbox((8, 8), text, font=font)
    draw.rectangle((6, 6, text_box[2] + 8, text_box[3] + 8), fill=(0, 0, 0))
    draw.text((8, 8), text, fill=(255, 255, 255), font=font)


def frame_to_display_image(frame):
    image = frame.to_image().convert('RGB')
    display_size = _display_size_for_frame(frame, image.size)
    if display_size == image.size:
        return image
    return image.resize(display_size, Image.Resampling.BILINEAR)


def _display_size_for_frame(frame, image_size):
    width, height = image_size
    sar = getattr(frame, 'sample_aspect_ratio', None)
    numerator = getattr(sar, 'numerator', None)
    denominator = getattr(sar, 'denominator', None)
    if not numerator or not denominator or numerator == denominator:
        return image_size

    display_width = max(1, int(round(width * numerator / denominator)))
    return display_width, height


def _format_frame_geometry(frame, image):
    frame_width = getattr(frame, 'width', image.width)
    frame_height = getattr(frame, 'height', image.height)
    sar = getattr(frame, 'sample_aspect_ratio', None)
    sar_text = f", sample aspect ratio {sar}" if sar else ""
    if (frame_width, frame_height) == image.size:
        return f"[INFO] Camera frame size: {image.width}x{image.height}{sar_text}"
    return (
        f"[INFO] Camera frame size: {frame_width}x{frame_height}{sar_text}; "
        f"saving/displaying as {image.width}x{image.height}"
    )


def main():
    parser = argparse.ArgumentParser(description='Run YOLOv8 object detection on a Windows camera using optional PyAV.')
    parser.add_argument('--model', type=str, default='yolov8s.onnx', help='Path to ONNX model')
    parser.add_argument('--camera', type=str, default='Integrated Camera', help='DirectShow camera name')
    parser.add_argument('--list-devices', action='store_true', help='List DirectShow camera devices and exit')
    parser.add_argument('--output', type=str, default='outputs\\camera', help='Directory for annotated camera frames')
    parser.add_argument('--backend', type=str, default='qnn', choices=['qnn', 'cpu'], help='Execution backend')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='NMS IoU threshold')
    parser.add_argument('--max-det', type=int, default=100, help='Maximum detections per frame')
    parser.add_argument('--duration', type=float, default=None, help='Run duration in seconds')
    parser.add_argument('--max-frames', type=int, default=None, help='Maximum frames to process')
    parser.add_argument('--save-every', type=int, default=15, help='Save every Nth annotated frame; use 0 to disable')
    parser.add_argument('--width', type=int, default=None, help='Requested camera width')
    parser.add_argument('--height', type=int, default=None, help='Requested camera height')
    parser.add_argument('--fps', type=int, default=None, help='Requested camera frame rate')
    parser.add_argument('--pixel-format', type=str, default=None, help='Requested DirectShow pixel format')
    args = parser.parse_args()

    try:
        if args.list_devices:
            list_devices()
            return

        if not Path(args.model).exists():
            raise FileNotFoundError(f"Model not found: {args.model}")

        detect_camera(
            model_path=args.model,
            camera=args.camera,
            output_dir=args.output,
            backend=args.backend,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            max_detections=args.max_det,
            duration=args.duration,
            max_frames=args.max_frames,
            save_every=args.save_every,
            width=args.width,
            height=args.height,
            fps=args.fps,
            pixel_format=args.pixel_format,
        )
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        raise SystemExit(1) from exc


if __name__ == '__main__':
    main()
