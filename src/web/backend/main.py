"""FastAPI backend for CPU DETR vehicle and license-plate detection."""

from __future__ import annotations

import base64
import json
from io import BytesIO
import os
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import warnings
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageFilter, ImageOps

try:
    import cv2
except ImportError:  # pragma: no cover - OCR still degrades gracefully.
    cv2 = None

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file(PROJECT_ROOT / ".env")
load_env_file(PROJECT_ROOT / "vehicle-&-license-plate-detection-ui" / ".env")

TORCH_CACHE_DIR = PROJECT_ROOT / ".cache" / "torch"
TORCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE_DIR))

MODEL_PATH = PROJECT_ROOT / "models" / "detr" / "6" / "best.pt"
MODEL_LOAD_PATH = PROJECT_ROOT / "models" / "detr" / "6" / "hf_model"
PLATE_CLASS = "license_plate_2line"
VEHICLE_CLASSES = {"motorcycle", "car", "truck", "bus", "van"}
ALL_CLASSES = (*sorted(VEHICLE_CLASSES), "license_plate", PLATE_CLASS)
ALLOWED_OCR_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-."
GEMINI_OCR_MODEL = os.environ.get("GEMINI_OCR_MODEL", "gemini-3.6-flash")

DetectionMode = Literal["plate_only", "vehicle_and_plate"]

app = FastAPI(title="DETR Vehicle and License Plate Detection API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model: Any | None = None
model_backend = "detr"
detr_model: Any = None
detr_processor: Any = None
vietocr_predictor: Any = None
vietocr_error: str | None = None
gemini_error: str | None = None


def load_model_by_name() -> None:
    """Load the DETR checkpoint and keep it on CPU for inference."""
    global model, model_backend, detr_model, detr_processor

    load_ocr_models()
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"DETR checkpoint not found: {MODEL_PATH}")
    if not MODEL_LOAD_PATH.is_dir():
        raise FileNotFoundError(f"DETR model directory not found: {MODEL_LOAD_PATH}")
    try:
        from transformers import AutoConfig, AutoImageProcessor, AutoModelForObjectDetection
    except ImportError as error:  # pragma: no cover - handled at runtime.
        raise RuntimeError(
            "The 'transformers' package is required to run the DETR checkpoint."
        ) from error

    detr_config = AutoConfig.from_pretrained(
        str(MODEL_LOAD_PATH),
        local_files_only=True,
    )
    detr_model = AutoModelForObjectDetection.from_config(detr_config)
    load_detr_checkpoint_weights(detr_model)
    detr_processor = AutoImageProcessor.from_pretrained(
        str(MODEL_LOAD_PATH),
        local_files_only=True,
        use_fast=False,
    )
    detr_model.eval()
    model = detr_model
    model_backend = "detr"


def load_detr_checkpoint_weights(detector: Any) -> None:
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"Unsupported DETR checkpoint format: {MODEL_PATH}")

    detector_state = {
        key.removeprefix("detector."): value
        for key, value in state_dict.items()
        if str(key).startswith("detector.")
    }
    if not detector_state:
        detector_state = state_dict

    missing, unexpected = detector.load_state_dict(detector_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "DETR checkpoint did not match the runtime model. "
            f"Missing keys: {len(missing)}. Unexpected keys: {len(unexpected)}."
        )


@app.on_event("startup")
def load_model() -> None:
    load_model_by_name()


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": model is not None,
        "model": model_backend,
        "modelPath": str(MODEL_PATH),
        "device": "cpu",
        "ocr": current_ocr_engine(),
        "ocrError": gemini_error or vietocr_error,
    }


@app.post("/api/detect")
async def detect(
    image: UploadFile = File(...),
    mode: DetectionMode = Form("vehicle_and_plate"),
    confidence: float = Form(0.25),
) -> dict[str, Any]:
    if model is None:
        load_model_by_name()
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
    counts = build_counts(detections)
    postprocess_ms = elapsed_ms(started_postprocess)

    speed = getattr(result, "speed", {}) or {}
    speed = {"inference": wall_predict_ms, "preprocess": preprocess_ms, "postprocess": postprocess_ms}
    inference_ms = float(speed.get("inference") or wall_predict_ms)
    total_ms = elapsed_ms(started_total)
    fps = round(1000 / total_ms) if total_ms > 0 else 0

    model_name_label = "DETR CPU Plate Only" if mode == "plate_only" else "DETR CPU Vehicle + Plate"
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
        "coordinateFormat": "frontend_percent_xywh_from_model_pixel_xyxy",
        "counts": counts,
        "totalVehicles": sum(counts[class_name] for class_name in VEHICLE_CLASSES),
        "totalPlates": counts["license_plate"] + counts[PLATE_CLASS],
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "ocrEngine": current_ocr_engine(),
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
            "debug": detection_debug(box, x1, y1, x2, y2, image_width, image_height),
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
        detection["debug"]["ocrCrop"] = {
            "xyxy": list(padded_box(detection["_xyxy"], image.width, image.height, padding_ratio=0.12)),
            "paddingRatio": 0.12,
        }
        vehicle = find_enclosing_vehicle(detection["_xyxy"], vehicles)
        if vehicle is not None:
            detection["vehicleType"] = title_class(vehicle["class"])

        text, ocr_confidence, ocr_candidates = run_ocr(image, detection["_xyxy"])
        detection["debug"]["ocrCandidates"] = ocr_candidates[:8]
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


def detection_debug(
    box: Any,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
) -> dict[str, Any]:
    width = x2 - x1
    height = y2 - y1
    raw: dict[str, Any] = {}
    for attr in ("xyxy", "xywh", "xyxyn", "xywhn"):
        value = getattr(box, attr, None)
        if value is not None:
            try:
                raw[attr] = [round(float(item), 4) for item in value[0].tolist()]
            except Exception:
                raw[attr] = str(value)
    return {
        "raw": raw,
        "pixel": {
            "xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "width": round(width, 2),
            "height": round(height, 2),
            "aspectRatio": round(width / max(1.0, height), 4),
            "areaRatio": round((width * height) / max(1, image_width * image_height), 6),
        },
    }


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
) -> tuple[str | None, float | None, list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    candidates.extend(run_gemini_candidates(image, box))
    best = best_ocr_candidate(candidates)
    if best is not None:
        ranked = sorted(candidates, key=lambda item: float(item.get("score", -1)), reverse=True)
        confidence = best.get("confidence")
        return (
            str(best["normalizedText"]),
            confidence if isinstance(confidence, float) else None,
            ranked,
        )

    candidates.extend(run_vietocr_candidates(image, box))
    best = best_ocr_candidate(candidates)
    if best is not None:
        ranked = sorted(candidates, key=lambda item: float(item.get("score", -1)), reverse=True)
        confidence = best.get("confidence")
        return (
            str(best["normalizedText"]),
            confidence if isinstance(confidence, float) else None,
            ranked,
        )

    ranked = sorted(candidates, key=lambda item: float(item.get("score", -1)), reverse=True)
    return None, None, ranked


def best_ocr_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_score = -1.0
    for candidate in candidates:
        text = postprocess_vietnam_plate(str(candidate.get("text", "")))
        confidence = candidate.get("confidence")
        score = plate_text_score(text, confidence if isinstance(confidence, float) else None)
        if not is_plausible_plate_text(text):
            score = -1.0
        candidate["normalizedText"] = text
        candidate["score"] = round(score, 4)
        if score > best_score:
            best = candidate
            best_score = score

    if best is None or not best.get("normalizedText"):
        return None
    return best


def run_gemini_candidates(
    image: Image.Image,
    box: tuple[float, float, float, float],
) -> list[dict[str, Any]]:
    api_key = os.environ.get("GEMINI")
    if not api_key:
        return [
            {
                "engine": "gemini",
                "variant": "missing-key",
                "text": "",
                "confidence": None,
                "error": "GEMINI is not set in .env",
            }
        ]

    x1, y1, x2, y2 = padded_box(box, image.width, image.height, padding_ratio=0.12)
    crop = image.crop((x1, y1, x2, y2))
    raw_crop_base64 = encode_image_base64(crop)

    result = predict_gemini_plate_text(raw_crop_base64, api_key)
    return [
        {
            "engine": "gemini",
            "variant": "raw-crop",
            "sentImageDataUrl": f"data:image/jpeg;base64,{raw_crop_base64}",
            "sentImageSize": {"width": crop.width, "height": crop.height},
            **result,
        }
    ]


def predict_gemini_plate_text(
    raw_crop_base64: str,
    api_key: str,
) -> dict[str, Any]:
    global gemini_error

    prompt = (
        "Bien so xe bao nhieu? Chi doc bien so Viet Nam trong anh crop nay. "
        "Bo qua label/bounding box cua model neu co. "
        "Tra ve duy nhat bien so, khong giai thich. "
        "Neu bien so co 2 dong, doc dong tren truoc roi dong duoi. "
        "Chi dung cac ky tu: 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-. "
        "Neu khong doc duoc thi tra ve N/A."
    )
    parts: list[dict[str, Any]] = [
        {"text": prompt},
        {
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": raw_crop_base64,
            }
        },
    ]

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 32,
        },
    }
    gemini_model = GEMINI_OCR_MODEL.removeprefix("models/")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{gemini_model}:generateContent?key={api_key}"
    )
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        gemini_error = f"Gemini HTTP {error.code}"
        return {"text": "", "confidence": None, "error": gemini_error}
    except (URLError, TimeoutError, json.JSONDecodeError) as error:
        gemini_error = f"Gemini unavailable: {error}"
        return {"text": "", "confidence": None, "error": gemini_error}

    gemini_error = None
    text = extract_gemini_text(data)
    normalized_text = normalize_plate_text(text)
    if is_empty_ocr_text(normalized_text):
        normalized_text = ""
    return {"text": normalized_text, "confidence": None, "rawResponse": text}


def is_empty_ocr_text(text: str) -> bool:
    compact = re.sub(r"[^A-Z0-9]", "", text.upper())
    return compact in {"", "N", "NA", "NONE", "NULL", "UNREADABLE"}


def extract_gemini_text(data: dict[str, Any]) -> str:
    texts: list[str] = []
    for candidate in data.get("candidates", []):
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            text = part.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
    return " ".join(texts).strip()


def encode_image_base64(image: Image.Image) -> str:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=92)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def load_ocr_models() -> None:
    """Load local VietOCR once; Gemini is called lazily per plate crop."""
    load_vietocr_model()


def load_ocr_model() -> None:
    load_ocr_models()


def load_vietocr_model() -> None:
    """Load VietOCR once for local fallback OCR."""
    global vietocr_predictor, vietocr_error
    if vietocr_predictor is not None:
        return

    weights_path = PROJECT_ROOT / "models" / "ocr" / "vietocr" / "vgg_seq2seq.pth"
    config_path = PROJECT_ROOT / "config" / "vietocr_vgg_seq2seq.yml"
    if not weights_path.is_file():
        vietocr_error = f"VietOCR weights not found: {weights_path}"
        return
    if not config_path.is_file():
        vietocr_error = f"VietOCR config not found: {config_path}"
        return

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="pkg_resources is deprecated as an API.*",
                category=UserWarning,
            )
            from vietocr.tool.config import Cfg
            from vietocr.tool.predictor import Predictor

        config = Cfg.load_config_from_file(str(config_path))
        config["device"] = "cpu"
        config["weights"] = str(weights_path)
        config["predictor"]["beamsearch"] = False
        vietocr_predictor = Predictor(config)
        vietocr_error = None
    except Exception as error:  # pragma: no cover - depends on local runtime packages.
        vietocr_predictor = None
        vietocr_error = str(error)


def run_vietocr(
    image: Image.Image,
    box: tuple[float, float, float, float],
) -> tuple[str | None, float | None]:
    candidates = run_vietocr_candidates(image, box)
    if not candidates:
        return None, None

    best: dict[str, Any] | None = None
    best_score = -1.0
    for candidate in candidates:
        normalized = postprocess_vietnam_plate(str(candidate.get("text", "")))
        confidence = candidate.get("confidence")
        score = plate_text_score(normalized, confidence if isinstance(confidence, float) else None)
        if score > best_score:
            best = candidate
            best_score = score
    if best is None:
        return None, None
    confidence = best.get("confidence")
    return (
        postprocess_vietnam_plate(str(best.get("text", ""))),
        confidence if isinstance(confidence, float) else None,
    )


def run_vietocr_candidates(
    image: Image.Image,
    box: tuple[float, float, float, float],
) -> list[dict[str, Any]]:
    if vietocr_predictor is None:
        return []

    x1, y1, x2, y2 = padded_box(box, image.width, image.height, padding_ratio=0.12)
    crop = image.crop((x1, y1, x2, y2))
    rectified = rectify_plate_crop(crop)
    prepared_crops = [
        prepare_plate_crop_for_vietocr(crop),
        prepare_plate_crop_for_vietocr(rectified),
    ]

    candidates: list[dict[str, Any]] = []
    for prepared in prepared_crops:
        crop_name = "rectified" if prepared is prepared_crops[1] else "raw"
        for rotation_index, rotated in enumerate(rotated_plate_candidates(prepared)):
            text, confidence = predict_vietocr_text(rotated)
            candidates.append(
                {
                    "engine": "vietocr",
                    "variant": f"{crop_name}:rot{rotation_index}:full",
                    "text": text,
                    "confidence": confidence,
                }
            )
            if should_split_plate(rotated):
                top, bottom = split_plate_lines(rotated)
                top_text, top_confidence = predict_vietocr_text(top)
                bottom_text, bottom_confidence = predict_vietocr_text(bottom)
                combined_text = combine_plate_lines(top_text, bottom_text)
                confidences = [
                    value for value in (top_confidence, bottom_confidence) if value is not None
                ]
                combined_confidence = sum(confidences) / len(confidences) if confidences else None
                candidates.append(
                    {
                        "engine": "vietocr",
                        "variant": f"{crop_name}:rot{rotation_index}:split",
                        "text": combined_text,
                        "confidence": combined_confidence,
                    }
                )

    return candidates


def predict_vietocr_text(crop: Image.Image) -> tuple[str, float | None]:
    try:
        text, probability = vietocr_predictor.predict(crop, return_prob=True)
    except Exception:
        return "", None
    try:
        confidence = float(probability)
    except (TypeError, ValueError):
        confidence = None
    return normalize_plate_text(text), confidence


def prepare_plate_crop_for_vietocr(crop: Image.Image) -> Image.Image:
    crop = ImageOps.autocontrast(crop.convert("RGB"))
    crop = crop.filter(ImageFilter.SHARPEN)
    if crop.height < 48:
        scale = max(2, int(64 / max(1, crop.height)))
        crop = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS)
    return crop


def rectify_plate_crop(crop: Image.Image) -> Image.Image:
    if cv2 is None:
        return crop

    array = np.asarray(crop.convert("RGB"))
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edged = cv2.Canny(gray, 50, 160)
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return crop

    crop_area = crop.width * crop.height
    candidates = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
    for contour in candidates:
        area = cv2.contourArea(contour)
        if area < crop_area * 0.08:
            continue
        rect = cv2.minAreaRect(contour)
        (center_x, center_y), (rect_w, rect_h), _ = rect
        if rect_w < 8 or rect_h < 8:
            continue

        source = order_points(cv2.boxPoints(rect).astype("float32"))
        width = int(max(np.linalg.norm(source[2] - source[3]), np.linalg.norm(source[1] - source[0])))
        height = int(max(np.linalg.norm(source[1] - source[2]), np.linalg.norm(source[0] - source[3])))
        if width <= 0 or height <= 0:
            continue
        if height > width:
            width, height = height, width
        ratio = width / max(1, height)
        if not 1.0 <= ratio <= 6.5:
            continue

        destination = np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype="float32",
        )
        matrix = cv2.getPerspectiveTransform(source, destination)
        warped = cv2.warpPerspective(array, matrix, (width, height))
        return Image.fromarray(warped)

    return crop


def order_points(points: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    sums = points.sum(axis=1)
    rect[0] = points[np.argmin(sums)]
    rect[2] = points[np.argmax(sums)]

    diffs = np.diff(points, axis=1)
    rect[1] = points[np.argmin(diffs)]
    rect[3] = points[np.argmax(diffs)]
    return rect


def rotated_plate_candidates(crop: Image.Image) -> list[Image.Image]:
    rotations = [crop, crop.rotate(180, expand=True)]
    if crop.height > crop.width * 0.8:
        rotations.extend(
            [
                crop.rotate(90, expand=True),
                crop.rotate(270, expand=True),
            ]
        )
    return rotations


def should_split_plate(crop: Image.Image) -> bool:
    ratio = crop.width / max(1, crop.height)
    return crop.height >= 24 and ratio < 4.0


def split_plate_lines(crop: Image.Image) -> tuple[Image.Image, Image.Image]:
    width, height = crop.size
    midpoint = height // 2
    overlap = max(2, height // 16)
    top = crop.crop((0, 0, width, min(height, midpoint + overlap)))
    bottom = crop.crop((0, max(0, midpoint - overlap), width, height))
    return top, bottom


def combine_plate_lines(top_text: str, bottom_text: str) -> str:
    top = postprocess_vietnam_plate(top_text).replace(" ", "")
    bottom = postprocess_vietnam_plate(bottom_text).replace(" ", "")
    if top and bottom:
        return f"{top}-{bottom}" if "-" not in top else f"{top}{bottom}"
    return top or bottom


def plate_text_score(text: str, confidence: float | None) -> float:
    if not text:
        return -1.0
    compact = text.replace(" ", "")
    alnum_count = sum(char.isalnum() for char in compact)
    separator_count = sum(char in "-." for char in compact)
    pattern_bonus = 0.0
    if re.search(r"\d{2}[A-Z]\d?", compact):
        pattern_bonus += 2.0
    if re.search(r"\d{3,5}[.]?\d{0,3}$", compact):
        pattern_bonus += 1.5
    if 6 <= alnum_count <= 10:
        pattern_bonus += 1.0
    if len(compact) > 12:
        pattern_bonus -= 2.0
    return alnum_count + separator_count * 0.2 + pattern_bonus + (confidence or 0.0)


def is_plausible_plate_text(text: str) -> bool:
    compact = re.sub(r"[^A-Z0-9]", "", text.upper())
    if len(compact) < 6 or len(compact) > 12:
        return False
    digit_count = sum(char.isdigit() for char in compact)
    letter_count = sum(char.isalpha() for char in compact)
    if digit_count < 4:
        return False
    if not re.search(r"\d{2}[A-Z]", compact):
        return digit_count >= 6 and letter_count <= 2
    return True


def current_ocr_engine() -> str:
    if os.environ.get("GEMINI"):
        return "gemini"
    if vietocr_predictor is not None:
        return "vietocr"
    return "unavailable"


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


def postprocess_vietnam_plate(value: str) -> str:
    compact = normalize_plate_text(value).replace(" ", "")
    if not compact:
        return ""

    compact = compact.replace("_", "-")
    chars = [char for char in compact if char in ALLOWED_OCR_CHARS]
    compact = "".join(chars)
    if not compact:
        return ""

    raw_alnum = re.sub(r"[^A-Z0-9]", "", compact)
    corrected: list[str] = []
    for index, char in enumerate(raw_alnum):
        if should_be_digit(index, raw_alnum):
            corrected.append({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8"}.get(char, char))
        else:
            corrected.append(char)
    alnum = "".join(corrected)

    prefix_length = vietnam_plate_prefix_length(alnum)
    if prefix_length is None or len(alnum) <= prefix_length:
        return compact.strip("-.")

    prefix = alnum[:prefix_length]
    suffix = alnum[prefix_length:]
    if len(suffix) >= 5:
        suffix = f"{suffix[:-2]}.{suffix[-2:]}"

    if prefix_length == 4:
        return f"{prefix[:2]}-{prefix[2:]}-{suffix}".strip("-.")
    return f"{prefix}-{suffix}".strip("-.")


def vietnam_plate_prefix_length(text: str) -> int | None:
    if not re.match(r"^\d{2}[A-Z]", text):
        return None
    if len(text) >= 9 and text[3].isdigit():
        return 4
    return 3


def should_be_digit(index: int, text: str) -> bool:
    if index < 2:
        return True
    if index == 3 and len(text) >= 9 and re.match(r"^[0-9OQDSZBIL]{2}[A-Z]", text):
        return True
    if index > 3 and text[index - 1] in "-.":
        return True
    if index >= 4 and any(char.isdigit() for char in text[:index]):
        return True
    return False


def title_class(class_name: str) -> str:
    return class_name.replace("_", " ").title()


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(value, maximum))


def elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000
