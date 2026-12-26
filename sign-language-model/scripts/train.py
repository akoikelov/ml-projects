"""Шаг 2. Обучаем классификатор на точках руки.

Запуск:
    python scripts/train.py

Пробуем две простые модели (случайный лес и небольшую нейросеть),
выбираем ту, что точнее на отложенной выборке, и сохраняем в models/classifier.joblib.
"""
import argparse
from collections import Counter
from pathlib import Path

import _path  # noqa: F401
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.dataset import load
from src.landmarks import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "landmarks.csv"))
    ap.add_argument("--out", default=str(ROOT / "models" / "classifier.joblib"))
    args = ap.parse_args()

    X, y = load(Path(args.data))
    counts = Counter(y.tolist())
    print(f"Примеров: {len(y)}, классов: {len(counts)}")
    print("По классам:", dict(sorted(counts.items())))
    too_few = [c for c, n in counts.items() if n < 10]
    if too_few:
        raise SystemExit(f"Слишком мало примеров для: {too_few}. Нужно хотя бы 10 на класс.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    candidates = {
        "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(128, 64), max_iter=600, early_stopping=True, random_state=42)),
    }
    best_name, best_model, best_acc = None, None, -1.0
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"{name}: точность на тесте {acc:.3f}")
        if acc > best_acc:
            best_name, best_model, best_acc = name, model, acc

    print(f"\nЛучшая модель: {best_name}\n")
    y_pred = best_model.predict(X_test)
    print(classification_report(y_test, y_pred, zero_division=0))

    # Самые частые путаницы — подскажут, какие буквы дозаписать
    labels = sorted(counts)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    np.fill_diagonal(cm, 0)
    pairs = sorted(((cm[i, j], labels[i], labels[j]) for i in range(len(labels))
                    for j in range(len(labels)) if cm[i, j]), reverse=True)[:5]
    if pairs:
        print("Чаще всего путает:")
        for n, a, b in pairs:
            print(f"  {a} -> {b}: {n} раз")

    # Переобучаем на всех данных и сохраняем
    best_model.fit(X, y)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "labels": labels}, args.out)
    print(f"\nМодель сохранена: {args.out}")


if __name__ == "__main__":
    main()
