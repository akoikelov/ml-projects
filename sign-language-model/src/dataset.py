"""Чтение и запись CSV с признаками: label, f0 ... f62."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .landmarks import NUM_FEATURES

HEADER = ["label"] + [f"f{i}" for i in range(NUM_FEATURES)]


def append_rows(csv_path: Path, rows: list[tuple[str, np.ndarray]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(HEADER)
        for label, feats in rows:
            writer.writerow([label] + [f"{v:.6f}" for v in feats])


def load(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    labels, feats = [], []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            labels.append(row[0])
            feats.append([float(v) for v in row[1:]])
    return np.array(feats, dtype=np.float32), np.array(labels)
