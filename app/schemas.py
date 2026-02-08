"""
Pydantic-схемы для API.

Позволяют формализовать контракт ответа,
что важно для интеграции с BI / ERP.
"""

from pydantic import BaseModel
from typing import List


class Detection(BaseModel):
    sku: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]


class DetectionResponse(BaseModel):
    detections: List[Detection]
