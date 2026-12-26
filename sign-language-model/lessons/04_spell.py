import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
model = joblib.load(ROOT / 'models' / 'letters_model.joblib')['model']
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
               (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


class Speller:
    def __init__(self, hold=12, min_conf=0.7, release=5, space=30):
        self.hold, self.min_conf, self.release, self.space = hold, min_conf, release, space
        self.text = ''
        self.candidate, self.count = None, 0
        self.last_typed = None
        self.empty = 0

    def update(self, label, conf):
        if label is None or conf < self.min_conf:
            self.empty += 1
            if self.empty >= self.release:
                self.last_typed = None
                self.candidate, self.count = None, 0
            if self.empty == self.space and self.text and not self.text.endswith(' '):
                self.text += ' '
            return
        self.empty = 0
        if label == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = label, 1
        if self.count == self.hold and label != self.last_typed:
            self.text += label
            self.last_typed = label

    @property
    def progress(self):
        return min(self.count / self.hold, 1.0)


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
speller = Speller()

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                       int((time.monotonic() - t0) * 1000))
    h, w = frame.shape[:2]
    label, conf = None, 0.0
    if result.hand_landmarks:
        pts = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
        side = result.handedness[0][0].category_name
        xy = [(int(x * w), int(y * h)) for x, y, _ in pts]
        for a, b in CONNECTIONS:
            cv2.line(frame, xy[a], xy[b], (255, 255, 255), 2)
        proba = model.predict_proba([normalize(pts, side)])[0]
        label, conf = model.classes_[proba.argmax()], float(proba.max())

    speller.update(label, conf)

    # текущая буква и полоска удержания
    if speller.candidate:
        cv2.putText(frame, speller.candidate, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5)
        cv2.rectangle(frame, (20, 110), (20 + int(200 * speller.progress), 125), (0, 255, 0), -1)
        cv2.rectangle(frame, (20, 110), (220, 125), (255, 255, 255), 1)
    # набранный текст внизу
    cv2.rectangle(frame, (0, h - 70), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, speller.text[-30:] + '_', (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3)
    cv2.imshow('spell', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key in (8, 127):          # Backspace (на Mac это 127)
        speller.text = speller.text[:-1]
    elif key == ord('c'):
        speller.text = ''

cap.release()
detector.close()
cv2.destroyAllWindows()
print('Текст:', speller.text)