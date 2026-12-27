"""Шаг 1а. Записываем свои жесты с веб-камеры.

Запуск:
    python scripts/collect_data.py                      # английский алфавит (статичные буквы)
    python scripts/collect_data.py --labels А,Б,В,Г     # свои метки, хоть русские

Управление в окне:
    ПРОБЕЛ  — записать серию кадров для текущей буквы (по умолчанию 150)
    N / P   — следующая / предыдущая буква
    Q       — выход

Совет: во время записи слегка двигайте и поворачивайте руку, меняйте
расстояние до камеры. Так модель увидит больше вариантов одного жеста.
"""
import argparse
import time
from pathlib import Path

import _path  # noqa: F401
import cv2

from src.dataset import append_rows
from src.draw import put_text
from src.landmarks import ROOT, create_detector, detect, draw_hand, normalize

# Буквы ASL, которые показываются статично. J и Z требуют движения — их пока пропускаем.
ASL_STATIC = list("ABCDEFGHIKLMNOPQRSTUVWXY")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=",".join(ASL_STATIC), help="метки через запятую")
    ap.add_argument("--samples", type=int, default=150, help="кадров за одну серию")
    ap.add_argument("--out", default=str(ROOT / "data" / "landmarks.csv"))
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    labels = [s.strip() for s in args.labels.split(",") if s.strip()]
    idx = 0
    recording = 0
    buffer = []
    counts = {l: 0 for l in labels}

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Не удалось открыть камеру. На macOS разрешите доступ к камере "
                         "для Терминала/VS Code в Настройках > Конфиденциальность.")
    detector = create_detector(video=True)
    t0 = time.monotonic()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # как в зеркале — так удобнее
        ts = int((time.monotonic() - t0) * 1000)
        points, hand = detect(detector, frame, ts)
        label = labels[idx]

        if points is not None:
            draw_hand(frame, points)
            if recording > 0:
                buffer.append((label, normalize(points, hand)))
                recording -= 1
                if recording == 0:
                    append_rows(Path(args.out), buffer)
                    counts[label] += len(buffer)
                    print(f"Сохранено {len(buffer)} примеров для '{label}'")
                    buffer = []

        status = f"ЗАПИСЬ... {recording}" if recording else "ПРОБЕЛ - запись, N/P - буква, Q - выход"
        put_text(frame, f"Буква: {label}   (записано в этой сессии: {counts[label]})", (10, 10))
        put_text(frame, status, (10, 50), size=22,
                 color=(0, 0, 255) if recording else (255, 255, 255))
        if points is None:
            put_text(frame, "Рука не найдена", (10, 85), size=22, color=(0, 200, 255))
        cv2.imshow("collect", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        if recording == 0:
            if key == ord(" "):
                recording = args.samples
            elif key in (ord("n"), ord("N")):
                idx = (idx + 1) % len(labels)
            elif key in (ord("p"), ord("P")):
                idx = (idx - 1) % len(labels)

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print("Итого за сессию:", {k: v for k, v in counts.items() if v})


if __name__ == "__main__":
    main()
