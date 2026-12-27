"""Шаг 3. Переводим жесты с веб-камеры в текст в реальном времени.

Запуск:
    python scripts/live_demo.py

Держите жест примерно полсекунды — буква добавится в строку.
    ПРОБЕЛ — пробел, BACKSPACE — стереть букву, C — очистить, Q — выход
"""
import argparse
import time
from collections import deque

import _path  # noqa: F401
import cv2
import joblib

from src.draw import put_text
from src.landmarks import ROOT, create_detector, detect, draw_hand, normalize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "classifier.joblib"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--hold", type=int, default=15, help="сколько кадров держать жест")
    ap.add_argument("--min-conf", type=float, default=0.6, help="минимальная уверенность")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model = bundle["model"]

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Не удалось открыть камеру.")
    detector = create_detector(video=True)
    t0 = time.monotonic()

    recent = deque(maxlen=args.hold)  # последние предсказания для сглаживания
    text = ""
    last_added = None  # чтобы одна удерживаемая буква не печаталась много раз

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        ts = int((time.monotonic() - t0) * 1000)
        points, hand = detect(detector, frame, ts)

        caption = "Покажите руку"
        if points is None:
            recent.clear()
            last_added = None
        else:
            draw_hand(frame, points)
            probs = model.predict_proba([normalize(points, hand)])[0]
            best = probs.argmax()
            label, conf = model.classes_[best], probs[best]
            caption = f"{label}  {conf:.0%}"
            recent.append(label if conf >= args.min_conf else None)
            stable = len(recent) == recent.maxlen and len(set(recent)) == 1 and recent[0]
            if stable and label != last_added:
                text += {"space": " ", "del": ""}.get(label, label)
                if label == "del":
                    text = text[:-1]
                last_added = label

        h = frame.shape[0]
        put_text(frame, caption, (10, 10), size=40, color=(0, 255, 0))
        cv2.rectangle(frame, (0, h - 60), (frame.shape[1], h), (0, 0, 0), -1)
        put_text(frame, text[-40:] + "_", (10, h - 55), size=36)
        cv2.imshow("sign -> text", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        elif key == ord(" "):
            text += " "
        elif key in (8, 127):
            text = text[:-1]
        elif key in (ord("c"), ord("C")):
            text = ""

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print("Итоговый текст:", text)


if __name__ == "__main__":
    main()
