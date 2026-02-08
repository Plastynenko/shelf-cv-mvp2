"""
Вспомогательные функции:
- визуализация bounding box
"""

import cv2


def draw_boxes(image, detections):
    """
    Рисует bounding box на изображении.

    :param image: исходное изображение
    :param detections: список детекций
    :return: изображение с bbox
    """
    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        label = f"{det['sku']} ({det['confidence']:.2f})"

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    return image
