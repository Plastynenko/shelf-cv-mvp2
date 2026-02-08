"""
FastAPI сервис для демонстрации CV-системы.

Реализует endpoint /detect,
принимающий изображение торговой полки.
"""

from fastapi import FastAPI, UploadFile, File
import numpy as np
import cv2

from app.model import run_inference
from app.config import CONFIDENCE_THRESHOLD, CLASS_ID_TO_SKU
from app.utils import draw_boxes
from app.schemas import DetectionResponse, Detection

app = FastAPI(
    title="Shelf CV MVP",
    description="Прототип системы распознавания товаров на полках",
    version="0.1"
)


@app.post("/detect", response_model=DetectionResponse)
async def detect(file: UploadFile = File(...)):
    """
    Детекция товаров на изображении торговой полки.
    """

    # Читаем изображение
    contents = await file.read()
    np_image = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_image, cv2.IMREAD_COLOR)

    results = run_inference(image)

    detections = []

    for box in results.boxes:
        conf = float(box.conf)
        if conf < CONFIDENCE_THRESHOLD:
            continue

        class_id = int(box.cls)
        sku = CLASS_ID_TO_SKU.get(class_id, "UNKNOWN_SKU")

        bbox = box.xyxy.tolist()[0]

        detections.append({
            "sku": sku,
            "confidence": conf,
            "bbox": bbox
        })

    # Визуализация (для демо)
    annotated = draw_boxes(image.copy(), detections)
    cv2.imwrite("outputs/annotated/result.jpg", annotated)

    return {
        "detections": detections
    }
