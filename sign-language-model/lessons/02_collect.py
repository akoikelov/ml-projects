import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / 'models' / 'hand_landmarker.task'
OUT = ROOT / 'data' / 'letters.csv'
LETTERS = ['A', 'B', 'C', 'L', 'V', 'Y']
SAMPLES_PER_BURST = 100
EVERY_NTH_FRAME = 2
SESSION = datetime.now().strftime('%Y%m%d-%H%M')   # одна сессия = один запуск скрипта
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
               (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def normalize(points, side):
    p = points - points[0]
    p = p / np.linalg.norm(p[9, :2])
    if side == 'Left':
        p[:, 0] *= -1
    return p.flatten()


def save(rows):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new_file = not OUT.exists()
    with open(OUT, 'a', newline='') as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(['label', 'hand', 'session'] + [f'f{i}' for i in range(63)])
        writer.writerows(rows)


REF_DIR = ROOT / 'data' / 'reference'


def load_reference(letter, size=200):
    """Картинка-подсказка для буквы из data/reference/<буква>.png или .jpg."""
    for ext in ('png', 'jpg', 'jpeg'):
        path = REF_DIR / f'{letter}.{ext}'
        if not path.exists():
            continue
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 2:                      # чёрно-белая -> 3 канала
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:                # прозрачный фон PNG -> белый
            alpha = img[:, :, 3:] / 255.0
            img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
        h, w = img.shape[:2]
        k = size / max(h, w)                   # уменьшаем до size пикселей
        return cv2.resize(img, (int(w * k), int(h * k)))
    return None


refs = {l: load_reference(l) for l in LETTERS}


detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=vision.RunningMode.VIDEO, num_hands=1))

cap = cv2.VideoCapture(0)
t0 = time.monotonic()
idx = 0              # какая буква сейчас выбрана
to_record = 0        # сколько ещё примеров записать в текущей серии
buffer = []
frame_no = 0
counts = {l: 0 for l in LETTERS}

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    frame_no += 1
    clean = frame.copy()   # кадр без рисунков, для сохранения подсказки
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                       int((time.monotonic() - t0) * 1000))
    letter = LETTERS[idx]

    if result.hand_landmarks:
        lm = result.hand_landmarks[0]
        pts = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
        side = result.handedness[0][0].category_name
        h, w = frame.shape[:2]
        xy = [(int(x * w), int(y * h)) for x, y, _ in pts]
        for a, b in CONNECTIONS:
            cv2.line(frame, xy[a], xy[b], (255, 255, 255), 2)

        if to_record > 0 and frame_no % EVERY_NTH_FRAME == 0:
            buffer.append([letter, side, SESSION] + [f'{v:.5f}' for v in normalize(pts, side)])
            to_record -= 1
            if to_record == 0:
                save(buffer)
                counts[letter] += len(buffer)
                print(f'{letter}: сохранено {len(buffer)}')
                buffer = []

    color = (0, 0, 255) if to_record else (0, 255, 0)
    status = f'REC {to_record}' if to_record else 'SPACE=rec  N/P=letter  S=save hint  Q=quit'
    cv2.putText(frame, f'{letter}  ({counts[letter]})', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 3)
    cv2.putText(frame, status, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    ref = refs[letter]
    if ref is not None:                    # подсказка в правом верхнем углу
        rh, rw = ref.shape[:2]
        frame[10:10 + rh, -rw - 10:-10] = ref
    cv2.imshow('collect', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if to_record == 0:
        if key == ord(' '):
            to_record = SAMPLES_PER_BURST
        elif key == ord('n'):
            idx = (idx + 1) % len(LETTERS)
        elif key == ord('p'):
            idx = (idx - 1) % len(LETTERS)
        elif key == ord('s'):              # сохранить текущий кадр как подсказку
            REF_DIR.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(REF_DIR / f'{letter}.jpg'), clean)
            refs[letter] = load_reference(letter)

cap.release()
detector.close()
cv2.destroyAllWindows()
print('Итого за сессию:', counts)