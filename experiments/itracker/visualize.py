"""Run an exported gaze model on a folder of photos and save annotated images."""

import argparse
import logging
import math
from pathlib import Path

import cv2
import numpy as np
from components.dataset.gaze_dataset import crop_resize, face_grid_from_box, scale_boxes
from components.utils.onnx_export import OnnxModel
from PIL import Image, ImageDraw, ImageOps

LOG = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FaceEyesDetector:
    """OpenCV Haar detectors; the largest face and one eye per image half are used."""

    def __init__(self):
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError("Haar detection requires OpenCV 4 (install opencv-python-headless>=4.12,<5)")
        cascade_dir = Path(cv2.data.haarcascades)
        self.face = cv2.CascadeClassifier(str(cascade_dir / "haarcascade_frontalface_default.xml"))
        self.eye = cv2.CascadeClassifier(str(cascade_dir / "haarcascade_eye.xml"))
        if self.face.empty() or self.eye.empty():
            raise RuntimeError(f"Unable to load OpenCV face/eye cascades from {cascade_dir}")

    def detect(self, image: Image.Image, need_eyes: bool):
        gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
        faces = self.face.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(faces) == 0:
            return None, "No face detected"
        face = max(faces, key=lambda box: box[2] * box[3])
        x, y, w, h = (int(value) for value in face)
        boxes = {"face": (x, y, w, h)}
        if need_eyes:
            eyes = self.eye.detectMultiScale(gray[y : y + h, x : x + w], scaleFactor=1.1, minNeighbors=5)
            # Do not mistake overlapping detections on one side for two distinct eyes.
            halves = [
                [eye for eye in eyes if (eye[0] + eye[2] / 2 < w / 2) == image_left and eye[1] + eye[3] / 2 < h * 0.65]
                for image_left in (True, False)
            ]
            if any(not half for half in halves):
                return None, "Could not detect both eyes"
            for name, half in zip(("right_eye", "left_eye"), halves):
                ex, ey, ew, eh = max(half, key=lambda box: box[2] * box[3])
                boxes[name] = (x + int(ex), y + int(ey), int(ew), int(eh))
        return boxes, None


def prepare_inputs(image, boxes, image_size, grid_size, input_names, face_scale, eye_scale, square_eyes):
    face = scale_boxes(np.asarray([boxes["face"]]), face_scale)[0]
    crops = {"face": face}
    for name in ("left_eye", "right_eye"):
        if name in input_names:
            crops[name] = scale_boxes(np.asarray([boxes[name]]), eye_scale, square_eyes)[0]
    inputs = {
        name: crop_resize(image, box, image_size).unsqueeze(0) for name, box in crops.items() if name in input_names
    }
    if "face_grid" in input_names:
        import torch

        inputs["face_grid"] = torch.from_numpy(face_grid_from_box(face, image.width, image.height, grid_size))[None]
    return inputs, crops


def render(image, boxes, prediction, message=None):
    panel_width = 320
    canvas = Image.new("RGB", (image.width + panel_width, max(image.height, 320)), "white")
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    for name, box in boxes.items():
        x, y, w, h = (float(value) for value in box)
        draw.rectangle((x, y, x + w, y + h), outline="lime" if name == "face" else "cyan", width=2)
    left = image.width
    draw.text((left + 10, 10), "Gaze relative to camera (cm)", fill="black")
    if message:
        draw.text((left + 10, 40), message, fill="red")
        return canvas
    x, y = (float(value) for value in prediction)
    draw.text((left + 10, 35), f"x: {x:+.2f}   y: {y:+.2f} cm", fill="black")
    draw.text((left + 10, 55), "x right, y up; not image coordinates", fill="black")
    cx, cy, radius = left + panel_width // 2, 195, 110
    extent = max(1.0, abs(x), abs(y))
    scale = radius / extent
    draw.text((left + 10, 75), f"Axis extent: +/-{extent:.1f} cm", fill="black")
    draw.line((cx - radius, cy, cx + radius, cy), fill="gray", width=1)
    draw.line((cx, cy - radius, cx, cy + radius), fill="gray", width=1)
    draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill="black")
    px, py = cx + x * scale, cy - y * scale
    draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill="red")
    return canvas


def visualize(input_dir, onnx_path, output_dir, face_scale=1.0, eye_scale=1.0, square_eyes=False):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {input_dir}")
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("Input and output directories must be different")
    images = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"No supported images found in {input_dir}")
    if not all(math.isfinite(scale) and scale > 0 for scale in (face_scale, eye_scale)):
        raise ValueError("Face and eye scales must be finite and positive")

    model = OnnxModel(onnx_path)
    metadata = model.session.get_modelmeta().custom_metadata_map
    if metadata.get("format") != "itracker-gaze-v1":
        raise ValueError("Expected an ONNX model exported by experiments.itracker.export_onnx")
    image_size, grid_size = int(metadata["image_size"]), int(metadata["grid_size"])
    detector = FaceEyesDetector()
    output_dir.mkdir(parents=True, exist_ok=True)
    successes = 0
    for path in images:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        boxes, error = detector.detect(image, bool({"left_eye", "right_eye"} & set(model.input_names)))
        if error:
            LOG.warning("%s: %s", path, error)
            result = render(image, {}, None, error)
        else:
            inputs, crops = prepare_inputs(
                image, boxes, image_size, grid_size, model.input_names, face_scale, eye_scale, square_eyes
            )
            prediction = model(*(inputs[name] for name in model.input_names))["gaze"][0].numpy()
            if prediction.shape != (2,) or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid gaze prediction for {path}: {prediction}")
            result = render(image, crops, prediction)
            successes += 1
        result.save(output_dir / f"{path.name}.png")
    LOG.info("Processed %d images; %d predictions", len(images), successes)
    if not successes:
        raise RuntimeError(f"No gaze predictions; see annotated images in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Folder of photos (not searched recursively)")
    parser.add_argument("--onnx", required=True, help="ONNX file from export_onnx")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--face-scale", type=float, default=1.0)
    parser.add_argument("--eye-scale", type=float, default=1.0)
    parser.add_argument("--square-eyes", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    visualize(args.input_dir, args.onnx, args.output_dir, args.face_scale, args.eye_scale, args.square_eyes)


if __name__ == "__main__":
    main()
