"""Шаг 1б. Достаём точки руки из готового датасета картинок.

Ожидается структура «одна папка = один класс», например ASL Alphabet с Kaggle:
    asl_alphabet_train/A/*.jpg, asl_alphabet_train/B/*.jpg, ...

Запуск:
    python scripts/extract_from_images.py path/to/asl_alphabet_train --per-class 300
"""
import argparse
import random
from pathlib import Path

import _path  # noqa: F401
import cv2

from src.dataset import append_rows
from src.landmarks import ROOT, create_detector, detect, normalize

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="папка с подпапками-классами")
    ap.add_argument("--per-class", type=int, default=300, help="сколько картинок брать из класса")
    ap.add_argument("--skip", default="nothing", help="классы, которые пропустить, через запятую")
    ap.add_argument("--out", default=str(ROOT / "data" / "landmarks.csv"))
    args = ap.parse_args()

    skip = {s.strip().lower() for s in args.skip.split(",") if s.strip()}
    detector = create_detector(video=False)
    random.seed(0)

    for class_dir in sorted(p for p in Path(args.folder).iterdir() if p.is_dir()):
        if class_dir.name.lower() in skip:
            continue
        files = [f for f in class_dir.iterdir() if f.suffix.lower() in IMAGE_EXT]
        random.shuffle(files)
        rows, tried = [], 0
        for f in files:
            if len(rows) >= args.per_class:
                break
            tried += 1
            img = cv2.imread(str(f))
            if img is None:
                continue
            points, hand = detect(detector, img)
            if points is not None:
                rows.append((class_dir.name, normalize(points, hand)))
        append_rows(Path(args.out), rows)
        print(f"{class_dir.name}: рука найдена на {len(rows)} из {tried} картинок")
    detector.close()


if __name__ == "__main__":
    main()
