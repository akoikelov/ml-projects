"""
Тест wake-word с микрофона прямо из корня проекта.

Запуск (из папки wake-word-model):
    python wake.py                      # последняя дообученная модель из models/
    python wake.py --model old          # исходная модель akylay_kws_V_1.pth
    python wake.py --model models/akylay_kws_finetuned_20261203_1359.pth
    python wake.py --model models/experiments/K2.pth                     # эксперимент (порог и «2 из 3» — из K2.json)
    python wake.py --model models/experiments/small/M1.pth               # маленькая модель (память GRU — из M1.json)
    python wake.py --model models/ensembles/M1_M2_and.json               # ансамбль из train_11_ensemble.ipynb
    python wake.py --threshold 0.9      # свой порог
    python wake.py --confirm / --no-confirm   # включить / выключить правило «2 из 3»
    python wake.py --once               # остановиться после первого срабатывания

По умолчанию скрипт слушает бесконечно (Ctrl+C — выход) и после каждого
срабатывания продолжает слушать: так удобно проверить много попыток подряд.

Порог: если рядом с весами лежит .json от ноутбуков обучения, берётся
recommended_threshold / threshold оттуда, иначе 0.95 (порог устройства).
Правило «2 из 3»: срабатываем, только если порог пройден в двух из трёх
последних окон (медиана трёх вероятностей). Пороги из train_07…train_11
подобраны именно для него, поэтому оно включается само, если в .json
стоит confirm_2of3 = true.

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
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Akylai_SS_GRun_client"))   # чтобы найти пакет wake_model

from wake_model.model import (  # noqa: E402
    CHECKPOINT_PATH, WAKE_CLASS_INDEX, CRNN, TaskConfig, LogMelspec, load_model, normalize_energy,
)

# Параметры потока (совпадают с config.py устройства)
FORMAT = pyaudio.paFloat32   # float32 в [-1, 1]
CHANNELS = 1                 # моно
RATE = 16000                 # 16 кГц
CHUNK = 1280                 # 80 мс за одно чтение
BUFFER_SIZE = 13             # 13 × 80 мс = 1.04 с — окно модели
DEVICE_THRESHOLD = 0.95      # порог устройства
COOLDOWN_S = 1.5             # пауза после срабатывания, чтобы одно слово не сработало несколько раз


class Ensemble(nn.Module):
    """Несколько моделей как одна (как в train_11_ensemble.ipynb).

    На выходе «логиты» (0, logit(p)), поэтому softmax(...)[1] = вероятность ансамбля.
    Правила: «среднее» (взвешенное среднее вероятностей), «логиты» (среднее логитов),
    «И» (минимум — уверены все), «ИЛИ» (максимум).
    """

    def __init__(self, members, mode="среднее", weights=None):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.mode = mode
        self.register_buffer("w", torch.tensor(weights or [1.0] * len(members), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        P = torch.stack([F.softmax(m(x), -1)[:, WAKE_CLASS_INDEX] for m in self.members])
        w = (self.w / self.w.sum())[:, None]
        if self.mode == "среднее":
            p = (w * P).sum(0)
        elif self.mode == "логиты":
            p = torch.sigmoid((w * torch.logit(P.clamp(1e-6, 1 - 1e-6))).sum(0))
        elif self.mode == "И":
            p = P.min(0).values
        else:
            p = P.max(0).values
        p = p.clamp(1e-7, 1 - 1e-7)
        return torch.stack([torch.zeros_like(p), torch.logit(p)], -1)


def resolve_model(arg: str | None) -> Path:
    """'old' → исходные веса; путь → он; ничего → самая свежая модель из models/."""
    if arg == "old":
        return CHECKPOINT_PATH
    if arg:
        p = Path(arg)
        return p if p.is_absolute() else (ROOT / p)
    found = sorted((ROOT / "models").glob("akylay_kws_finetuned_*.pth"))
    return found[-1] if found else CHECKPOINT_PATH


def read_meta(model_path: Path) -> dict:
    """Описание модели: сам .json (ансамбль) или .json рядом с .pth; иначе пусто."""
    meta = model_path if model_path.suffix == ".json" else model_path.with_suffix(".json")
    return json.loads(meta.read_text()) if meta.exists() else {}


def build_model(model_path: Path, meta: dict) -> nn.Module:
    """Ансамбль (.json со списком members), маленькая модель (hidden в .json) или обычная CRNN с памятью 32."""
    if model_path.suffix == ".json":
        members = []
        for mb in meta["members"]:
            m = CRNN(TaskConfig(hidden_size=mb["hidden"]))
            m.load_state_dict(torch.load(ROOT / mb["path"], map_location="cpu"))
            members.append(m.eval())
        return Ensemble(members, meta.get("mode", "среднее"), meta.get("weights")).eval()
    return load_model(model_path, TaskConfig(hidden_size=int(meta.get("hidden", 32))))


def resolve_threshold(arg: float | None, meta: dict) -> float:
    if arg is not None:
        return arg
    thr = meta.get("recommended_threshold", meta.get("threshold"))   # models/, models/experiments/, models/ensembles/
    return float(thr) if thr is not None else DEVICE_THRESHOLD


def main() -> None:
    ap = argparse.ArgumentParser(description="Тест «АкылАй» с микрофона")
    ap.add_argument("--model", help="'old', путь к .pth, путь к .json ансамбля или пусто (последняя из models/)")
    ap.add_argument("--threshold", type=float, help="порог срабатывания")
    ap.add_argument("--confirm", dest="confirm", action="store_true", default=None,
                    help="правило «2 из 3» (по умолчанию — как в .json модели)")
    ap.add_argument("--no-confirm", dest="confirm", action="store_false", help="выключить правило «2 из 3»")
    ap.add_argument("--once", action="store_true", help="выйти после первого срабатывания")
    ap.add_argument("--quiet", action="store_true", help="печатать только P ≥ 0.3 и срабатывания")
    args = ap.parse_args()

    model_path = resolve_model(args.model)
    meta = read_meta(model_path)
    threshold = resolve_threshold(args.threshold, meta)
    confirm = bool(meta.get("confirm_2of3", False)) if args.confirm is None else args.confirm
    model = build_model(model_path, meta)
    melspec = LogMelspec(TaskConfig(hidden_size=32))           # признаки у всех моделей одинаковые
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Модель: {model_path.relative_to(ROOT) if model_path.is_relative_to(ROOT) else model_path} ({n_params} параметров)")
    print(f"Порог: {threshold:.3f} | правило «2 из 3»: {'да' if confirm else 'нет'}")

    @torch.inference_mode()
    def proba(wave: torch.Tensor) -> float:
        if torch.norm(wave) == 0:                      # полная тишина: иначе nan при нормализации
            return 0.0
        mel = melspec(normalize_energy(wave).unsqueeze(0))
        return F.softmax(model(mel), dim=-1).squeeze()[WAKE_CLASS_INDEX].item()

    audio = pyaudio.PyAudio()
    stream = audio.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK)
    buffer: deque[torch.Tensor] = deque(maxlen=BUFFER_SIZE)
    last3: deque[float] = deque([0.0, 0.0, 0.0], maxlen=3)   # три последние вероятности для «2 из 3»
    hits, blocked_until = 0, 0.0
    print("Слушаю... (Ctrl+C — выход)")
    try:
        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)
            buffer.append(torch.frombuffer(bytearray(data), dtype=torch.float32))
            if len(buffer) < BUFFER_SIZE:
                continue
            p_raw = proba(torch.cat(tuple(buffer)))
            last3.append(p_raw)
            p = sorted(last3)[1] if confirm else p_raw   # медиана трёх = порог пройден в 2 из 3 окон
            now = time.monotonic()
            if p >= threshold and now >= blocked_until:
                hits += 1
                print(f"✅ АкылАй! P = {p:.3f}  (срабатывание №{hits})")
                if args.once:
                    break
                blocked_until = now + COOLDOWN_S
                buffer.clear()
                last3.extend([0.0, 0.0, 0.0])
            elif not args.quiet or p >= 0.3:
                print(f"P = {p:.3f}" + (f"  (окно {p_raw:.3f})" if confirm else ""))
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        stream.stop_stream()
        stream.close()
        audio.terminate()
        print(f"Всего срабатываний: {hits}")


if __name__ == "__main__":
    main()
