"""
Модуль работы с моделью компьютерного зрения.

Отвечает за:
- загрузку модели
- выполнение инференса
"""

from ultralytics import YOLO
from app.config import MODEL_PATH

# Загружаем модель один раз при старте сервиса
model = YOLO(MODEL_PATH)


def run_inference(image):
    """
    Запуск инференса модели YOLO.

    :param image: numpy array (BGR)
    :return: результат инференса
    """
    results = model(image)
    return results[0]
