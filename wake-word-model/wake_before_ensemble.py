"""
Тест wake-word с микрофона прямо из корня проекта.

Запуск (из папки wake-word-model):
    python wake.py                      # последняя дообученная модель из models/
    python wake.py --model old          # исходная модель akylay_kws_V_1.pth
    python wake.py --model models/akylay_kws_finetuned_20261203_1359.pth
    python wake.py --threshold 0.9      # свой порог
    python wake.py --once               # остановиться после первого срабатывания

По умолчанию скрипт слушает бесконечно (Ctrl+C — выход) и после каждого
срабатывания продолжает слушать: так удобно проверить много попыток подряд.

Порог: если рядом с весами лежит .json от train_wake_word.ipynb, берётся
recommended_threshold оттуда, иначе 0.95 (порог устройства).

Схема скользящего окна такая же, как в Akylai_SS_GRun_client/wake_model/wake.py:
    каждые 80 мс приходит чанк из 1280 отсчётов → deque(maxlen=13) хранит
    последние 13 чанков (1.04 с) → окно подаётся в модель.
Нужен PyAudio (uv sync --extra device; на Mac — см. SETUP.md).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import pyaudio
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Akylai_SS_GRun_client"))   # чтобы найти пакет wake_model

from wake_model.model import (  # noqa: E402
    CHECKPOINT_PATH, WAKE_CLASS_INDEX, TaskConfig, LogMelspec, load_model, normalize_energy,
)

# Параметры потока (совпадают с config.py устройства)
FORMAT = pyaudio.paFloat32   # float32 в [-1, 1]
CHANNELS = 1                 # моно
RATE = 16000                 # 16 кГц
CHUNK = 1280                 # 80 мс за одно чтение
BUFFER_SIZE = 13             # 13 × 80 мс = 1.04 с — окно модели
DEVICE_THRESHOLD = 0.95      # порог устройства
COOLDOWN_S = 1.5             # пауза после срабатывания, чтобы одно слово не сработало несколько раз


def resolve_model(arg: str | None) -> Path:
    """'old' → исходные веса; путь → он; ничего → самая свежая модель из models/."""
    if arg == "old":
        return CHECKPOINT_PATH
    if arg:
        p = Path(arg)
        return p if p.is_absolute() else (ROOT / p)
    found = sorted((ROOT / "models").glob("akylay_kws_finetuned_*.pth"))
    return found[-1] if found else CHECKPOINT_PATH


def resolve_threshold(arg: float | None, model_path: Path) -> float:
    if arg is not None:
        return arg
    meta = model_path.with_suffix(".json")
    if meta.exists():
        info = json.loads(meta.read_text())
        thr = info.get("recommended_threshold", info.get("threshold"))   # models/ или models/experiments/
        if thr is not None:
            return float(thr)
    return DEVICE_THRESHOLD


def main() -> None:
    ap = argparse.ArgumentParser(description="Тест «АкылАй» с микрофона")
    ap.add_argument("--model", help="'old', путь к .pth или пусто (последняя из models/)")
    ap.add_argument("--threshold", type=float, help="порог срабатывания")
    ap.add_argument("--once", action="store_true", help="выйти после первого срабатывания")
    ap.add_argument("--quiet", action="store_true", help="печатать только P ≥ 0.3 и срабатывания")
    args = ap.parse_args()

    model_path = resolve_model(args.model)
    threshold = resolve_threshold(args.threshold, model_path)
    config = TaskConfig(hidden_size=32)
    model = load_model(model_path, config)
    melspec = LogMelspec(config)
    print(f"Модель: {model_path.relative_to(ROOT) if model_path.is_relative_to(ROOT) else model_path}")
    print(f"Порог: {threshold:.2f}")

    @torch.inference_mode()
    def proba(wave: torch.Tensor) -> float:
        if torch.norm(wave) == 0:                      # полная тишина: иначе nan при нормализации
            return 0.0
        mel = melspec(normalize_energy(wave).unsqueeze(0))
        return F.softmax(model(mel), dim=-1).squeeze()[WAKE_CLASS_INDEX].item()

    audio = pyaudio.PyAudio()
    stream = audio.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK)
    buffer: deque[torch.Tensor] = deque(maxlen=BUFFER_SIZE)
    hits, blocked_until = 0, 0.0
    print("Слушаю... (Ctrl+C — выход)")
    try:
        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)
            buffer.append(torch.frombuffer(bytearray(data), dtype=torch.float32))
            if len(buffer) < BUFFER_SIZE:
                continue
            p = proba(torch.cat(tuple(buffer)))
            now = time.monotonic()
            if p >= threshold and now >= blocked_until:
                hits += 1
                print(f"✅ АкылАй! P = {p:.3f}  (срабатывание №{hits})")
                if args.once:
                    break
                blocked_until = now + COOLDOWN_S
                buffer.clear()
            elif not args.quiet or p >= 0.3:
                print(f"P = {p:.3f}")
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        stream.stop_stream()
        stream.close()
        audio.terminate()
        print(f"Всего срабатываний: {hits}")


if __name__ == "__main__":
    main()
