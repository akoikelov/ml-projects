"""Урок 6. Запись всего статичного алфавита ASL (24 буквы) + класс NONE.

Это расширенная версия 02_collect.py. Данные дописываются в тот же data/letters.csv,
поэтому твои прошлые записи A, B, C, L, V, Y тоже пойдут в дело.

Управление:
    ПРОБЕЛ  записать серию (100 примеров, ~7 секунд)
    N / P   следующая / предыдущая буква
    M       перейти к букве, у которой меньше всего примеров
    S       сохранить текущий кадр как картинку-подсказку для буквы
    Q       выход

Что такое NONE: «не буква». Во время записи NONE двигай рукой как попало:
опускай и поднимай, маши, почеши нос, держи расслабленную ладонь, делай переходы
между буквами. Тогда модель научится НЕ печатать букву, когда ты ничего не показываешь.
"""
import csv
import time
from collections import Counter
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
REF_DIR = ROOT / 'data' / 'reference'

# J и Z требуют движения, их записываем скриптом 05_record_motion.py
LETTERS = list('ABCDEFGHIKLMNOPQRSTUVWXY') + ['NONE']
SAMPLES_PER_BURST = 100
EVERY_NTH_FRAME = 2
TARGET_PER_SESSION = 200   # цель: 2 серии на букву за сессию
SESSION = datetime.now().strftime('%Y%m%d-%H%M')

# Короткие подсказки на экране (латиницей: cv2.putText не умеет кириллицу)
HINTS = {
    'A': 'fist, thumb on the side',
    'B': 'flat hand, fingers together, thumb across palm',
    'C': 'curved hand like holding a cup',
    'D': 'index up, other fingers touch thumb',
    'E': 'fingers bent down, thumb tucked under them',
    'F': 'index touches thumb (OK), 3 fingers up',
    'G': 'index and thumb point SIDEWAYS, parallel',
    'H': 'index + middle point SIDEWAYS together',
    'I': 'only pinky up',
    'K': 'index + middle up in V, thumb between them',
    'L': 'index up, thumb out: letter L',
    'M': 'thumb under 3 fingers (index, middle, ring)',
    'N': 'thumb under 2 fingers (index, middle)',
    'O': 'all fingers touch thumb: letter O',
    'P': 'like K but pointing DOWN',
    'Q': 'like G but pointing DOWN',
    'R': 'index and middle crossed',
    'S': 'fist, thumb across the front of fingers',
    'T': 'thumb between index and middle',
    'U': 'index + middle up, TOGETHER',
    'V': 'index + middle up, APART',
    'W': 'index, middle, ring up and apart',
    'X': 'index bent like a hook',
    'Y': 'thumb and pinky out',
    'NONE': 'random hand: rest, wave, move, transitions',
}
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
               (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def normalize(points, side):
    # Та же нормализация, что в уроке 2: иначе старые и новые данные будут несовместимы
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


def count_existing():
    # Сколько примеров каждой буквы уже есть в CSV (за все прошлые сессии)
    if not OUT.exists():
        return Counter()
    with open(OUT) as f:
        reader = csv.reader(f)
        next(reader)
        return Counter(row[0] for row in reader)


def load_reference(letter, size=200):
    for ext in ('png', 'jpg', 'jpeg'):
        path = REF_DIR / f'{letter}.{ext}'
        if not path.exists():
            continue
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            alpha = img[:, :, 3:] / 255.0
            img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
        h, w = img.shape[:2]
        k = size / max(h, w)
        return cv2.resize(img, (int(w * k), int(h * k)))
    return None


def put(frame, text, y, scale=0.8, color=(255, 255, 255), thick=2):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3)
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


refs = {l: load_reference(l) for l in LETTERS}
total = count_existing()
session_counts = Counter()

detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=vision.RunningMode.VIDEO, num_hands=1))
cap = cv2.VideoCapture(0)
t0 = time.monotonic()
idx = 0
to_record = 0
buffer = []
frame_no = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    frame_no += 1
    clean = frame.copy()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                       int((time.monotonic() - t0) * 1000))
    letter = LETTERS[idx]
    h, w = frame.shape[:2]

    if result.hand_landmarks:
        pts = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
        side = result.handedness[0][0].category_name
        xy = [(int(x * w), int(y * h)) for x, y, _ in pts]
        for a, b in CONNECTIONS:
            cv2.line(frame, xy[a], xy[b], (255, 255, 255), 2)

        if to_record > 0 and frame_no % EVERY_NTH_FRAME == 0:
            buffer.append([letter, side, SESSION] + [f'{v:.5f}' for v in normalize(pts, side)])
            to_record -= 1
            if to_record == 0:
                save(buffer)
                session_counts[letter] += len(buffer)
                total[letter] += len(buffer)
                print(f'{letter}: сохранено {len(buffer)} (всего {total[letter]})')
                buffer = []
    elif to_record > 0:
        put(frame, 'NO HAND - not recording', 170, color=(0, 200, 255))

    color = (0, 0, 255) if to_record else (0, 255, 0)
    put(frame, f'{letter}  {idx + 1}/{len(LETTERS)}', 50, scale=1.6, color=color, thick=3)
    put(frame, HINTS.get(letter, ''), 90, scale=0.7)
    put(frame, f'this session: {session_counts[letter]}/{TARGET_PER_SESSION}   total: {total[letter]}', 125, scale=0.7)
    status = f'REC {to_record}' if to_record else 'SPACE=rec N/P=letter M=least S=hint Q=quit'
    put(frame, status, h - 20, scale=0.7, color=color)

    # полоска прогресса сессии по всем буквам
    done = sum(min(session_counts[l], TARGET_PER_SESSION) for l in LETTERS)
    cv2.rectangle(frame, (10, 140), (10 + int(300 * done / (TARGET_PER_SESSION * len(LETTERS))), 150), (0, 255, 0), -1)
    cv2.rectangle(frame, (10, 140), (310, 150), (255, 255, 255), 1)

    ref = refs[letter]
    if ref is not None:
        rh, rw = ref.shape[:2]
        frame[10:10 + rh, -rw - 10:-10] = ref
    cv2.imshow('collect alphabet', frame)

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
        elif key == ord('m'):
            idx = min(range(len(LETTERS)), key=lambda i: session_counts[LETTERS[i]])
        elif key == ord('s'):
            REF_DIR.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(REF_DIR / f'{letter}.jpg'), clean)
            refs[letter] = load_reference(letter)

if buffer:                     # если вышли посреди серии, сохраняем то, что успели
    save(buffer)
    session_counts[buffer[0][0]] += len(buffer)
cap.release()
detector.close()
cv2.destroyAllWindows()
print('Записано за сессию:', dict(session_counts))
missing = [l for l in LETTERS if session_counts[l] < TARGET_PER_SESSION]
if missing:
    print('Меньше цели в этой сессии:', ' '.join(missing))
