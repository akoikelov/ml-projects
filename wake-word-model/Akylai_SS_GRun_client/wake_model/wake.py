"""
Демо wake-word с микрофона: слушает поток и печатает вероятность «АкылАй»,
пока она не превысит порог. Без VAD — модель вызывается на каждом чанке.

Запуск (из папки Akylai_SS_GRun_client или из wake_model):
    python wake_model/wake.py
Нужен PyAudio (uv sync --extra device; на Mac — см. SETUP.md).

Схема скользящего окна:
    каждые 80 мс приходит чанк из 1280 отсчётов → deque(maxlen=13) хранит
    последние 13 чанков (1.04 с) → окно склеивается и подаётся в get_proba.
"""

from __future__ import annotations

from collections import deque

import pyaudio
import torch

# Импорт работает и как часть пакета (wake_model.wake), и при запуске файла напрямую.
try:
    from .model import get_proba
except ImportError:
    from model import get_proba

# ---------------------------------------------------------------------------
# Параметры потока (совпадают с config.py устройства)
# ---------------------------------------------------------------------------
FORMAT = pyaudio.paFloat32   # отсчёты float32 в [-1, 1] — то, что ждёт get_proba
CHANNELS = 1                 # моно
RATE = 16000                 # 16 кГц — частота, на которой обучена модель
CHUNK = 1280                 # 1280 отсчётов = 80 мс за одно чтение
BUFFER_SIZE = 13             # 13 чанков × 80 мс = 1.04 с — окно модели
THRESHOLD = 0.95             # порог срабатывания


def open_stream(audio: pyaudio.PyAudio) -> pyaudio.Stream:
    """Открывает входной поток с микрофона по умолчанию."""
    return audio.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK,
    )


def listen_until_wake(stream: pyaudio.Stream, threshold: float = THRESHOLD) -> float:
    """Читает микрофон, пока вероятность ключевого слова не станет ≥ threshold.

    Returns:
        Вероятность, на которой произошло срабатывание.
    """
    buffer: deque[torch.Tensor] = deque(maxlen=BUFFER_SIZE)   # новый чанк вытесняет самый старый

    while True:
        # Сырые байты (CHUNK × 4 байта); exception_on_overflow=False — не падать при переполнении буфера
        data = stream.read(CHUNK, exception_on_overflow=False)
        chunk = torch.frombuffer(bytearray(data), dtype=torch.float32)   # (1280,) байты → float32 (bytearray: изменяемая копия, без предупреждения torch)
        buffer.append(chunk)

        if len(buffer) < BUFFER_SIZE:                         # окно ещё не набралось
            continue

        waveform = torch.cat(tuple(buffer))                   # (16640,) — 1.04 с звука
        prob_true = get_proba(waveform)
        print(f"Probability of AkylAi: {prob_true:.3f}")

        if prob_true >= threshold:
            return prob_true


def main() -> None:
    audio = pyaudio.PyAudio()
    stream = open_stream(audio)
    print("Recording...")
    try:
        prob = listen_until_wake(stream)
        # print(f"#_______ OY! _______#  (P = {prob:.3f})")

        if prob:
            print('AkylAi detected! (P = {:.3f})'.format(prob))
    except KeyboardInterrupt:                                 # Ctrl+C — аккуратно выходим
        print("\nStopped by user.")
    finally:
        # Поток и PortAudio закрываем всегда, даже при ошибке
        stream.stop_stream()
        stream.close()
        audio.terminate()
        print("Finished recording.")


if __name__ == "__main__":
    main()
