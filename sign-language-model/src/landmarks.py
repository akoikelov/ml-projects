"""Поиск руки на картинке и превращение её в 63 числа (21 точка x 3 координаты).

Мы не учим модель на пикселях. MediaPipe находит 21 ключевую точку кисти,
а наш классификатор учится уже на этих координатах. Это гораздо проще,
быстрее и требует намного меньше данных.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
NUM_FEATURES = 21 * 3

# Пары точек, которые соединяем линиями при рисовании скелета кисти
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # большой палец
    (0, 5), (5, 6), (6, 7), (7, 8),          # указательный
    (5, 9), (9, 10), (10, 11), (11, 12),     # средний
    (9, 13), (13, 14), (14, 15), (15, 16),   # безымянный
    (13, 17), (17, 18), (18, 19), (19, 20),  # мизинец
    (0, 17),
]


def ensure_model() -> Path:
    """Скачивает модель MediaPipe (~8 МБ) при первом запуске."""
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Скачиваю модель руки в {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def create_detector(video: bool = False, num_hands: int = 1):
    """video=True для потока с веб-камеры, False для отдельных фото."""
    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(ensure_model())),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_hands=num_hands,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def detect(detector, frame_bgr: np.ndarray, timestamp_ms: int | None = None):
    """Возвращает (точки 21x3 или None, 'Left'/'Right' или None)."""
    rgb = frame_bgr[:, :, ::-1].copy()
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    if timestamp_ms is None:
        result = detector.detect(image)
    else:
        result = detector.detect_for_video(image, timestamp_ms)
    if not result.hand_landmarks:
        return None, None
    hand = result.hand_landmarks[0]
    points = np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)
    handedness = result.handedness[0][0].category_name if result.handedness else None
    return points, handedness


def normalize(points: np.ndarray, handedness: str | None = None) -> np.ndarray:
    """Делает признаки независимыми от положения руки в кадре и её размера.

    1. Сдвигаем всё так, чтобы запястье (точка 0) было в начале координат.
    2. Делим на размер ладони, чтобы рука близко и далеко давала одно и то же.
    3. Отзеркаливаем левую руку, чтобы левши и правши выглядели одинаково.
    """
    pts = points.astype(np.float32).copy()
    pts -= pts[0]
    if handedness == "Left":
        pts[:, 0] *= -1
    scale = np.linalg.norm(pts[9, :2])  # запястье -> основание среднего пальца
    if scale < 1e-6:
        scale = float(np.abs(pts).max()) or 1.0
    pts /= scale
    return pts.flatten()


def draw_hand(frame_bgr: np.ndarray, points: np.ndarray) -> None:
    import cv2

    h, w = frame_bgr.shape[:2]
    xy = [(int(x * w), int(y * h)) for x, y, _ in points]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame_bgr, xy[a], xy[b], (255, 255, 255), 2)
    for p in xy:
        cv2.circle(frame_bgr, p, 4, (0, 140, 255), -1)
