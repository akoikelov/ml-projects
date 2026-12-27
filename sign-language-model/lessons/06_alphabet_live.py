"""Урок 6. Печатаем весь алфавит ASL жестами: 24 статичные буквы + J и Z по движению.

Нужно:
    models/alphabet_model.joblib  из ноутбука 06_full_alphabet.ipynb
    models/motion_model.joblib    из ноутбука 06, шаг 11 (или 05); без него J и Z не работают

Управление: BACKSPACE стереть букву, C очистить, Q выход.
"""
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hand_features import full_features, motion_features, normalize, palm_size  # noqa: E402

ROOT = HERE.parent
static_bundle = joblib.load(ROOT / 'models' / 'alphabet_model.joblib')
static_model = static_bundle['model']
MIN_CONF = static_bundle['threshold']

motion_model = None
motion_path = ROOT / 'models' / 'motion_model.joblib'
if motion_path.exists():
    mb = joblib.load(motion_path)
    if mb.get('demo'):
        print('motion_model обучена на демо-данных: J и Z отключены. Запиши клипы (05_record_motion.py) и перезапусти шаг 11 ноутбука 06.')
    else:
        motion_model, MOTION_T = mb['model'], mb['T']
        MOTION_THRESHOLD = mb.get('trim_threshold', 0.1)
else:
    print('Нет models/motion_model.joblib: J и Z отключены.')

BASE_POSE = {'J': 'I', 'Z': 'D'}   # с какой статичной позы начинается движущаяся буква
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
               (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


class Speller:
    """Из урока 4: удержание, отпускание, пробел по паузе. Плюс буквы с движением."""

    def __init__(self, hold=12, min_conf=0.7, release=5, space=30):
        self.hold, self.min_conf, self.release, self.space = hold, min_conf, release, space
        self.text = ''
        self.candidate, self.count = None, 0
        self.last_typed, self.last_time = None, 0.0
        self.empty = 0

    def _type(self, ch):
        self.text += ch
        self.last_typed, self.last_time = ch, time.monotonic()

    def update(self, label, conf):
        if label is None or label == 'NONE' or conf < self.min_conf:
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
            self._type(label)

    def interrupt(self):
        """Рука движется: сбрасываем удержание, но не считаем это паузой."""
        self.candidate, self.count = None, 0

    def type_motion(self, letter):
        """Напечатать J или Z. Если перед этим успела напечататься стартовая поза (I или D), убираем её."""
        base = BASE_POSE.get(letter)
        if base and self.text.endswith(base) and time.monotonic() - self.last_time < 2.0:
            self.text = self.text[:-1]
        self._type(letter)

    @property
    def progress(self):
        return min(self.count / self.hold, 1.0)


class MotionDetector:
    """Следит за скоростью запястья. Когда рука начала и закончила быстро двигаться, отдаёт клип."""

    def __init__(self, threshold=0.1, calm_frames=8, pre_roll=8, min_len=10, max_len=60):
        self.threshold, self.calm_frames = threshold, calm_frames
        self.pre_roll, self.min_len, self.max_len = pre_roll, min_len, max_len
        self.history = deque(maxlen=pre_roll)   # последние кадры до начала движения
        self.speeds = deque(maxlen=5)           # для сглаживания скорости
        self.prev = None
        self.moving = False
        self.clip = []
        self.calm = 0

    def update(self, pts):
        """pts: (21, 3) или None. Возвращает клип (N, 21, 3), когда движение закончилось, иначе None."""
        frame = pts if pts is not None else np.full((21, 3), np.nan, dtype=np.float32)
        if pts is not None and self.prev is not None:
            self.speeds.append(np.linalg.norm(pts[0, :2] - self.prev[0, :2]) / (palm_size(pts) + 1e-9))
        else:
            self.speeds.append(0.0)
        self.prev = pts
        speed = float(np.mean(self.speeds))
        self.history.append(frame)

        if not self.moving:
            if speed > self.threshold:
                self.moving, self.calm = True, 0
                self.clip = list(self.history)  # берём и кадры перед началом движения
            return None

        self.clip.append(frame)
        self.calm = self.calm + 1 if speed < self.threshold else 0
        if self.calm >= self.calm_frames or len(self.clip) >= self.max_len:
            self.moving = False
            clip, self.clip = self.clip, []
            if len(clip) >= self.min_len:
                return np.stack(clip)
        return None


detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=str(ROOT / 'models' / 'hand_landmarker.task')),
    running_mode=vision.RunningMode.VIDEO, num_hands=1))
cap = cv2.VideoCapture(0)
t0 = time.monotonic()
speller = Speller(min_conf=MIN_CONF)
motion = MotionDetector()
side = 'Right'
motion_msg, motion_msg_until = '', 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                       int((time.monotonic() - t0) * 1000))
    h, w = frame.shape[:2]
    pts, label, conf = None, None, 0.0
    if result.hand_landmarks:
        pts = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
        side = result.handedness[0][0].category_name
        xy = [(int(x * w), int(y * h)) for x, y, _ in pts]
        for a, b in CONNECTIONS:
            cv2.line(frame, xy[a], xy[b], (255, 255, 255), 2)
        proba = static_model.predict_proba([full_features(normalize(pts, side))])[0]
        label, conf = static_model.classes_[proba.argmax()], float(proba.max())

    clip = motion.update(pts)
    if motion.moving:
        speller.interrupt()                       # пока рука летит, статичные буквы не печатаем
    else:
        speller.update(label, conf)

    if clip is not None and motion_model is not None:
        f = motion_features(clip, side, T=MOTION_T, threshold=MOTION_THRESHOLD)
        if f is not None:
            mp_ = motion_model.predict_proba([f])[0]
            m_label, m_conf = motion_model.classes_[mp_.argmax()], float(mp_.max())
            if m_label in BASE_POSE and m_conf >= 0.6:
                speller.type_motion(m_label)
                motion_msg = f'{m_label} {m_conf:.0%}'
            else:
                motion_msg = f'motion: {m_label} {m_conf:.0%} (ignored)'
            motion_msg_until = time.monotonic() + 1.5

    # интерфейс
    if motion.moving:
        cv2.putText(frame, 'MOTION...', (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 200, 255), 4)
    elif speller.candidate:
        cv2.putText(frame, speller.candidate, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5)
        cv2.rectangle(frame, (20, 110), (20 + int(200 * speller.progress), 125), (0, 255, 0), -1)
        cv2.rectangle(frame, (20, 110), (220, 125), (255, 255, 255), 1)
    if label:
        cv2.putText(frame, f'{label} {conf:.0%}', (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    if time.monotonic() < motion_msg_until:
        cv2.putText(frame, motion_msg, (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    cv2.rectangle(frame, (0, h - 70), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, speller.text[-30:] + '_', (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3)
    cv2.imshow('ASL alphabet', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key in (8, 127):
        speller.text = speller.text[:-1]
    elif key == ord('c'):
        speller.text = ''

cap.release()
detector.close()
cv2.destroyAllWindows()
print('Текст:', speller.text)
