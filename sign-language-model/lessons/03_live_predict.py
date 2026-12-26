import time
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
bundle = joblib.load(ROOT / 'models' / 'letters_model.joblib')
model = bundle['model']
MIN_CONF = 0.7       # минимальная уверенность
WINDOW = 10          # сколько последних кадров учитываем
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
               (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def normalize(points, side):
    p = points - points[0]
    p = p / np.linalg.norm(p[9, :2])
    if side == 'Left':
        p[:, 0] *= -1
    return p.flatten()


detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=str(ROOT / 'models' / 'hand_landmarker.task')),
    running_mode=vision.RunningMode.VIDEO, num_hands=1))

cap = cv2.VideoCapture(0)
t0 = time.monotonic()
recent = deque(maxlen=WINDOW)   # очередь: старые элементы выпадают сами

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)     # так же, как при записи данных!
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                       int((time.monotonic() - t0) * 1000))
    shown = ''
    if result.hand_landmarks:
        pts = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
        side = result.handedness[0][0].category_name
        h, w = frame.shape[:2]
        xy = [(int(x * w), int(y * h)) for x, y, _ in pts]
        for a, b in CONNECTIONS:
            cv2.line(frame, xy[a], xy[b], (255, 255, 255), 2)

        proba = model.predict_proba([normalize(pts, side)])[0]
        best = proba.argmax()
        label, conf = model.classes_[best], proba[best]
        recent.append(label if conf >= MIN_CONF else None)

        top, votes = Counter(recent).most_common(1)[0]
        if top is not None and votes >= WINDOW * 0.7:
            shown = top
        # маленькая подпись: что модель думает прямо сейчас
        cv2.putText(frame, f'{label} {conf:.0%}', (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    else:
        recent.clear()

    cv2.putText(frame, shown or '-', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5)
    cv2.imshow('predict', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
detector.close()
cv2.destroyAllWindows()
