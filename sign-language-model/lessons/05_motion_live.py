import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
bundle = joblib.load(ROOT / 'models' / 'motion_model.joblib')
model, T, THRESHOLD = bundle['model'], bundle['T'], bundle['trim_threshold']
CLIP_FRAMES = 45


def palm_size(frame):
    return np.linalg.norm(frame[9, :2] - frame[0, :2])


def interp_columns(flat, src, dst):
    # Линейная интерполяция каждого столбца таблицы (кадры x числа)
    return np.stack([np.interp(dst, src, flat[:, j]) for j in range(flat.shape[1])], axis=1)


def features(points, side):
    # 1. заполнить кадры без руки
    flat = points.reshape(len(points), -1)
    ok = ~np.isnan(flat).any(axis=1)
    if ok.sum() < 2:
        return None
    idx = np.arange(len(flat))
    pts = interp_columns(flat[ok], idx[ok], idx).reshape(points.shape)
    # 2. нормализовать по клипу
    size = np.median([palm_size(f) for f in pts])
    pts = (pts - pts[0, 0]) / size
    if side == 'Left':
        pts[..., 0] *= -1
    # 3. обрезать неподвижные куски (скорость уже в «ладонях», т.к. нормализовали)
    speed = np.concatenate([[0], np.linalg.norm(np.diff(pts[:, 0, :2], axis=0), axis=1)])
    speed = np.convolve(speed, np.ones(5) / 5, mode='same')   # сглаживание, как в ноутбуке
    moving = np.where(speed > THRESHOLD)[0]
    if len(moving) >= 3:
        pts = pts[max(moving[0] - 2, 0):min(moving[-1] + 3, len(pts))]
    # 4. привести к T кадрам и развернуть в строку
    flat = pts.reshape(len(pts), -1)
    return interp_columns(flat, np.linspace(0, 1, len(pts)), np.linspace(0, 1, T)).flatten()


detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=str(ROOT / 'models' / 'hand_landmarker.task')),
    running_mode=vision.RunningMode.VIDEO, num_hands=1))
cap = cv2.VideoCapture(0)
t0 = time.monotonic()
recording, sides, answer = None, [], ''

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                       int((time.monotonic() - t0) * 1000))
    pts = np.full((21, 3), np.nan, dtype=np.float32)
    if result.hand_landmarks:
        pts = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
        sides.append(result.handedness[0][0].category_name)
        h, w = frame.shape[:2]
        for x, y, _ in pts:
            cv2.circle(frame, (int(x * w), int(y * h)), 4, (0, 140, 255), -1)

    if recording is not None:
        recording.append(pts)
        cv2.putText(frame, f'REC {CLIP_FRAMES - len(recording)}', (10, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        if len(recording) == CLIP_FRAMES:
            side = max(set(sides), key=sides.count) if sides else 'Right'
            f = features(np.stack(recording), side)
            if f is None:
                answer = '?'
            else:
                proba = model.predict_proba([f])[0]
                answer = f'{model.classes_[proba.argmax()]} {proba.max():.0%}'
            recording = None

    cv2.putText(frame, answer or 'SPACE = show a letter', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 3)
    cv2.imshow('motion', frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord(' ') and recording is None:
        recording, sides, answer = [], [], ''

cap.release()
detector.close()
cv2.destroyAllWindows()
