"""FastAPI backend for CPU YOLO vehicle and license-plate detection."""

from __future__ import annotations

from io import BytesIO
import os
import re
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps

try:
    import cv2
except ImportError:  # pragma: no cover - OCR still degrades gracefully.
    cv2 = None

try:
    import pytesseract
    from pytesseract import TesseractError, TesseractNotFoundError
except ImportError:  # pragma: no cover - handled at OCR call sites.
    pytesseract = None
    TesseractError = RuntimeError
    TesseractNotFoundError = RuntimeError

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ULTRALYTICS_CONFIG_DIR = PROJECT_ROOT / ".cache" / "ultralytics"
ULTRALYTICS_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

try:
    from ultralytics import YOLO
except ImportError as error:  # pragma: no cover - startup should make this clear.
    raise RuntimeError("The 'ultralytics' package is required to run the API.") from error


MODEL_PATHS = {
    "yolo": PROJECT_ROOT / "models" / "yolo" / "6" / "best.pt",
    "detr": PROJECT_ROOT / "models" / "detr" / "6" / "best.pt",
}
MODEL_LOAD_PATHS = {
    "yolo": MODEL_PATHS["yolo"],
    "detr": PROJECT_ROOT / "models" / "detr" / "6" / "hf_model",
}
IMAGE_SIZE = 640
PLATE_CLASS = "license_plate_2line"
VEHICLE_CLASSES = {"motorcycle", "car", "truck", "bus", "van"}
ALL_CLASSES = (*sorted(VEHICLE_CLASSES), "license_plate", PLATE_CLASS)

DetectionMode = Literal["plate_only", "vehicle_and_plate"]
DetectionModel = Literal["yolo", "detr"]

app = FastAPI(title="YOLO Vehicle and License Plate Detection API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model: YOLO | Any | None = None
model_backend: DetectionModel = "yolo"
detr_model: Any = None
detr_processor: Any = None


def load_model_by_name(model_name: DetectionModel = "yolo") -> None:
    """Load the selected checkpoint and keep it on CPU for inference."""
    global model, model_backend, detr_model, detr_processor

    configure_tesseract()
    selected_path = MODEL_PATHS[model_name]
    if not selected_path.is_file():
        raise FileNotFoundError(f"{model_name.upper()} checkpoint not found: {selected_path}")

    if model_name == "detr":
        runtime_path = MODEL_LOAD_PATHS["detr"]
        if not runtime_path.is_dir():
            raise FileNotFoundError(f"DETR model directory not found: {runtime_path}")
        try:
            from transformers import AutoImageProcessor, AutoModelForObjectDetection
        except ImportError as error:  # pragma: no cover - handled at runtime.
            raise RuntimeError(
                "The 'transformers' package is required to run the DETR checkpoint."
            ) from error

        detr_model = AutoModelForObjectDetection.from_pretrained(
            str(runtime_path),
            local_files_only=True,
        )
        detr_processor = AutoImageProcessor.from_pretrained(
            str(runtime_path),
            local_files_only=True,
        )
        model = detr_model
        model_backend = "detr"
        return

    model = YOLO(str(selected_path))
    model_backend = "yolo"
    detr_model = None
    detr_processor = None


@app.on_event("startup")
def load_model() -> None:
    load_model_by_name("yolo")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": model is not None,
        "model": model_backend,
        "modelPath": str(MODEL_PATHS[model_backend]),
        "device": "cpu",
        "ocr": "tesseract" if is_tesseract_available() else "unavailable",
    }


@app.post("/api/detect")
async def detect(
    image: UploadFile = File(...),
    mode: DetectionMode = Form("vehicle_and_plate"),
    confidence: float = Form(0.25),
    model_name: DetectionModel = Form("yolo"),
) -> dict[str, Any]:
    if model is None or model_backend != model_name:
        load_model_by_name(model_name)
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload must be an image file.")
    if not 0.0 <= confidence <= 1.0:
        raise HTTPException(status_code=400, detail="confidence must be between 0 and 1.")

    started_total = time.perf_counter()
    started_preprocess = time.perf_counter()
    try:
        image_bytes = await image.read()
        pil_image = Image.open(BytesIO(image_bytes))
        pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
    except Exception as error:
        raise HTTPException(status_code=400, detail="Could not decode image file.") from error

    image_width, image_height = pil_image.size
    preprocess_ms = elapsed_ms(started_preprocess)

    started_predict = time.perf_counter()
    started_postprocess = time.perf_counter()
    if model_name == "detr":
        result = predict_detr_image(
            image=pil_image,
            confidence=confidence,
        )
        wall_predict_ms = elapsed_ms(started_predict)
        detections = build_detections(
            result=result,
            image=pil_image,
            mode=mode,
            image_width=image_width,
            image_height=image_height,
        )
    else:
        results = model.predict(
            source=pil_image,
            device="cpu",
            imgsz=IMAGE_SIZE,
            conf=confidence,
            verbose=False,
        )
        wall_predict_ms = elapsed_ms(started_predict)
        result = results[0]
        detections = build_detections(
            result=result,
            image=pil_image,
            mode=mode,
            image_width=image_width,
            image_height=image_height,
        )
    counts = build_counts(detections)
    postprocess_ms = elapsed_ms(started_postprocess)

    speed = getattr(result, "speed", {}) or {}
    if model_name == "detr":
        speed = {"inference": wall_predict_ms, "preprocess": preprocess_ms, "postprocess": postprocess_ms}
    inference_ms = float(speed.get("inference") or wall_predict_ms)
    total_ms = elapsed_ms(started_total)
    fps = round(1000 / total_ms) if total_ms > 0 else 0

    model_label = "DETR" if model_name == "detr" else "YOLO"
    model_name_label = f"{model_label} CPU Plate Only" if mode == "plate_only" else f"{model_label} CPU Vehicle + Plate"
    return {
        "detections": detections,
        "inferenceTimeMs": round(inference_ms, 2),
        "preprocessTimeMs": round(float(speed.get("preprocess") or preprocess_ms), 2),
        "postprocessTimeMs": round(float(speed.get("postprocess") or postprocess_ms), 2),
        "totalTimeMs": round(total_ms, 2),
        "fps": fps,
        "imageWidth": image_width,
        "imageHeight": image_height,
        "modelName": model_name_label,
        "resolution": f"{image_width} x {image_height}",
        "counts": counts,
        "totalVehicles": sum(counts[class_name] for class_name in VEHICLE_CLASSES),
        "totalPlates": counts["license_plate"] + counts[PLATE_CLASS],
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }


def predict_detr_image(image: Image.Image, confidence: float) -> Any:
    if detr_model is None or detr_processor is None:
        raise RuntimeError("DETR model has not been loaded.")

    encoded = detr_processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        outputs = detr_model(**encoded)

    target_sizes = torch.tensor([image.size[::-1]], dtype=torch.long)
    processed = detr_processor.post_process_object_detection(
        outputs,
        threshold=0.0,
        target_sizes=target_sizes,
    )[0]

    scores = processed["scores"]
    labels = processed["labels"]
    boxes = processed["boxes"]
    mask = scores >= confidence
    filtered_boxes = boxes[mask]
    filtered_labels = labels[mask]
    filtered_scores = scores[mask]

    class_names = {
        int(key): str(value)
        for key, value in sorted(detr_model.config.id2label.items(), key=lambda item: int(item[0]))
    }
    synthetic_boxes = []
    for box, label, score in zip(filtered_boxes, filtered_labels, filtered_scores, strict=False):
        x1, y1, x2, y2 = [float(value) for value in box.tolist()]
        synthetic_boxes.append(
            type(
                "SyntheticBox",
                (),
                {
                    "xyxy": torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32),
                    "cls": torch.tensor([int(label)], dtype=torch.long),
                    "conf": torch.tensor([float(score)], dtype=torch.float32),
                },
            )()
        )

    return SimpleNamespace(
        names=class_names,
        boxes=synthetic_boxes,
    )


def build_detections(
    *,
    result: Any,
    image: Image.Image,
    mode: DetectionMode,
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    names = result.names if isinstance(result.names, dict) else dict(enumerate(result.names))
    raw: list[dict[str, Any]] = []

    for index, box in enumerate(boxes):
        class_id = int(box.cls.item())
        class_name = str(names.get(class_id, class_id))
        if mode == "plate_only" and class_name != PLATE_CLASS:
            continue
        if mode == "vehicle_and_plate" and class_name not in VEHICLE_CLASSES and class_name != PLATE_CLASS:
            continue

        x1, y1, x2, y2 = extract_pixel_xyxy(box, image_width, image_height)
        x1 = clamp(x1, 0, image_width)
        y1 = clamp(y1, 0, image_height)
        x2 = clamp(x2, 0, image_width)
        y2 = clamp(y2, 0, image_height)
        if x2 <= x1 or y2 <= y1:
            continue

        detection = {
            "id": f"det_{index}_{class_name}",
            "class": class_name,
            "confidence": round(float(box.conf.item()), 4),
            "x": round((x1 / image_width) * 100, 4),
            "y": round((y1 / image_height) * 100, 4),
            "width": round(((x2 - x1) / image_width) * 100, 4),
            "height": round(((y2 - y1) / image_height) * 100, 4),
            "_xyxy": (x1, y1, x2, y2),
        }
        if class_name in VEHICLE_CLASSES:
            detection["vehicleType"] = title_class(class_name)
        raw.append(detection)

    attach_plate_ocr_and_vehicle(raw, image)
    return [{key: value for key, value in item.items() if key != "_xyxy"} for item in raw]


def attach_plate_ocr_and_vehicle(detections: list[dict[str, Any]], image: Image.Image) -> None:
    vehicles = [item for item in detections if item["class"] in VEHICLE_CLASSES]
    for detection in detections:
        if detection["class"] != PLATE_CLASS:
            continue

        detection["plateType"] = "2-line"
        vehicle = find_enclosing_vehicle(detection["_xyxy"], vehicles)
        if vehicle is not None:
            detection["vehicleType"] = title_class(vehicle["class"])

        text, ocr_confidence = run_ocr(image, detection["_xyxy"])
        if text:
            detection["ocrText"] = text
        if ocr_confidence is not None:
            detection["ocrConfidence"] = round(ocr_confidence, 4)


def extract_pixel_xyxy(box: Any, image_width: int, image_height: int) -> tuple[float, float, float, float]:
    """Return pixel xyxy, guarding against normalized xyxy from alternate backends."""
    x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
    values = (x1, y1, x2, y2)
    if all(0.0 <= value <= 1.5 for value in values):
        return x1 * image_width, y1 * image_height, x2 * image_width, y2 * image_height
    return x1, y1, x2, y2


def find_enclosing_vehicle(
    plate_box: tuple[float, float, float, float],
    vehicles: list[dict[str, Any]],
) -> dict[str, Any] | None:
    center_x = (plate_box[0] + plate_box[2]) / 2
    center_y = (plate_box[1] + plate_box[3]) / 2
    enclosing: list[tuple[float, dict[str, Any]]] = []
    for vehicle in vehicles:
        x1, y1, x2, y2 = vehicle["_xyxy"]
        if x1 <= center_x <= x2 and y1 <= center_y <= y2:
            enclosing.append(((x2 - x1) * (y2 - y1), vehicle))
    if not enclosing:
        return None
    return min(enclosing, key=lambda item: item[0])[1]


def run_ocr(
    image: Image.Image,
    box: tuple[float, float, float, float],
) -> tuple[str | None, float | None]:
    if pytesseract is None:
        return None, None

    x1, y1, x2, y2 = padded_box(box, image.width, image.height)
    crop = image.crop((x1, y1, x2, y2))
    prepared = prepare_plate_crop(crop)
    config = "--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-. "

    try:
        data = pytesseract.image_to_data(
            prepared,
            config=config,
            output_type=pytesseract.Output.DICT,
        )
    except (TesseractError, TesseractNotFoundError, RuntimeError):
        return None, None

    tokens: list[str] = []
    confidences: list[float] = []
    for text, conf in zip(data.get("text", []), data.get("conf", []), strict=False):
        normalized = normalize_plate_text(text)
        if normalized:
            tokens.append(normalized)
            try:
                conf_value = float(conf)
            except (TypeError, ValueError):
                continue
            if conf_value >= 0:
                confidences.append(conf_value / 100)

    if not tokens:
        return None, None
    return " ".join(tokens), sum(confidences) / len(confidences) if confidences else None


def is_tesseract_available() -> bool:
    if pytesseract is None:
        return False
    configure_tesseract()
    try:
        pytesseract.get_tesseract_version()
    except (TesseractError, TesseractNotFoundError, RuntimeError):
        return False
    return True


def configure_tesseract() -> None:
    if pytesseract is None:
        return
    current = getattr(pytesseract.pytesseract, "tesseract_cmd", None)
    if current and Path(current).is_file():
        return

    candidates = [
        os.environ.get("TESSERACT_CMD"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            pytesseract.pytesseract.tesseract_cmd = candidate
            return


def prepare_plate_crop(crop: Image.Image) -> Image.Image:
    if cv2 is None:
        return crop
    array = np.asarray(crop.convert("RGB"))
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    scale = max(2, int(160 / max(1, gray.shape[0])))
    resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    filtered = cv2.bilateralFilter(resized, 7, 45, 45)
    _, thresholded = cv2.threshold(filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(thresholded)


def padded_box(
    box: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    padding_ratio: float = 0.08,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    pad_x = (x2 - x1) * padding_ratio
    pad_y = (y2 - y1) * padding_ratio
    return (
        int(clamp(x1 - pad_x, 0, image_width)),
        int(clamp(y1 - pad_y, 0, image_height)),
        int(clamp(x2 + pad_x, 0, image_width)),
        int(clamp(y2 + pad_y, 0, image_height)),
    )


def build_counts(detections: list[dict[str, Any]]) -> dict[str, int]:
    counts = {class_name: 0 for class_name in ALL_CLASSES}
    for detection in detections:
        class_name = detection["class"]
        if class_name in counts:
            counts[class_name] += 1
    return counts


def normalize_plate_text(value: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9.\-\s]", "", value.upper())
    return re.sub(r"\s+", " ", cleaned).strip()


def title_class(class_name: str) -> str:
    return class_name.replace("_", " ").title()


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(value, maximum))


def elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000
