import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'data' / 'motion'
LETTERS = ['I', 'J', 'D', 'Z']
CLIP_FRAMES = 45                      # ~1.5 секунды при 30 fps
SESSION = datetime.now().strftime('%Y%m%d-%H%M')
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
               (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=str(ROOT / 'models' / 'hand_landmarker.task')),
    running_mode=vision.RunningMode.VIDEO, num_hands=1))
cap = cv2.VideoCapture(0)
t0 = time.monotonic()
idx = 0
recording = None                      # список кадров во время записи, иначе None
sides = []                            # какая рука в каждом кадре записи
counts = {l: 0 for l in LETTERS}

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                       int((time.monotonic() - t0) * 1000))
    letter = LETTERS[idx]
    pts = np.full((21, 3), np.nan, dtype=np.float32)      # нет руки -> кадр из NaN
    if result.hand_landmarks:
        pts = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
        sides.append(result.handedness[0][0].category_name)
        h, w = frame.shape[:2]
        xy = [(int(x * w), int(y * h)) for x, y, _ in pts]
        for a, b in CONNECTIONS:
            cv2.line(frame, xy[a], xy[b], (255, 255, 255), 2)

    if recording is not None:
        recording.append(pts)
        left = CLIP_FRAMES - len(recording)
        cv2.putText(frame, f'REC {left}', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        if left == 0:
            side = max(set(sides), key=sides.count) if sides else 'Right'
            OUT.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(OUT / f'{letter}_{SESSION}_{time.time_ns()}.npz',
                                points=np.stack(recording), side=side, label=letter, session=SESSION)
            counts[letter] += 1
            recording = None
    else:
        cv2.putText(frame, 'SPACE=rec  N/P=letter  Q=quit', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(frame, f'{letter}  ({counts[letter]})', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 3)
    cv2.imshow('record motion', frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if recording is None:
        if key == ord(' '):
            recording, sides = [], []
        elif key == ord('n'):
            idx = (idx + 1) % len(LETTERS)
        elif key == ord('p'):
            idx = (idx - 1) % len(LETTERS)

cap.release()
detector.close()
cv2.destroyAllWindows()
print('Записано клипов:', counts)
