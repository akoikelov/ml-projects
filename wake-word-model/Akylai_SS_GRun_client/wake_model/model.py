"""
Wake-word модель «АкылАй»: признаки, архитектура CRNN и инференс.

Путь звука до ответа модели:

    аудио 16 кГц, 16 640 отсчётов (1.04 с)
      │  normalize_energy()      — выравниваем громкость (L2-норма → 7)
      ▼
    LogMelspec                   — log-mel спектрограмма (1, 40, 105)
      ▼
    CRNN                         — свёртка → GRU → attention → линейный слой
      ▼
    логиты (1, 2) → softmax → вероятность класса 1 («АкылАй»)

Публичный API (используется в app.py, wake.py и ноутбуках):
    model      — загруженная CRNN в режиме eval
    config     — TaskConfig с параметрами модели
    melspec    — извлекатель log-mel признаков
    get_proba  — вероятность ключевого слова для окна аудио

Важно: имена слоёв (conv, gru, attention.energy, classifier) совпадают с ключами
в файле весов akylay_kws_V_1.pth. Если их переименовать, веса перестанут загружаться.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------

#: Файл с обученными весами лежит рядом с этим модулем.
#: Путь строится от расположения файла, поэтому импорт работает из любой папки.
CHECKPOINT_PATH: Path = Path(__file__).resolve().parent / "akylay_kws_V_1.pth"

#: Параметры кадрирования спектрограммы (для 16 кГц).
N_FFT: int = 400        # длина окна БПФ: 400 отсчётов = 25 мс
WIN_LENGTH: int = 400   # длина оконной функции, совпадает с N_FFT
HOP_LENGTH: int = 160   # шаг между кадрами: 160 отсчётов = 10 мс → 100 кадров в секунду

#: Границы, в которые зажимается mel-спектр перед логарифмом (защита от log(0)).
MEL_CLAMP_MIN: float = 1e-9
MEL_CLAMP_MAX: float = 1e9

#: Номер класса «ключевое слово есть» в выходе модели (класс 0 — «нет»).
WAKE_CLASS_INDEX: int = 1


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class TaskConfig:
    """Гиперпараметры модели и признаков.

    Значения должны совпадать с теми, на которых обучались веса.
    """

    target_energy: float = 7                  # к какой L2-норме приводится окно перед признаками
    n_mels: int = 40                          # число mel-полос (высота «картинки»)
    cnn_out_channels: int = 8                 # число фильтров свёртки
    kernel_size: Tuple[int, int] = (5, 20)    # фильтр: 5 mel-полос × 20 кадров (200 мс)
    stride: Tuple[int, int] = (2, 8)          # шаг фильтра: 2 полосы × 8 кадров (80 мс)
    hidden_size: int = 64                     # размер памяти GRU (для весов V_1 используется 32!)
    gru_num_layers: int = 2                   # слоёв GRU друг над другом
    bidirectional: bool = False               # только слева направо — подходит для стриминга
    num_classes: int = 2                      # 0 — «нет слова», 1 — «АкылАй»
    sample_rate: int = 16000                  # частота дискретизации входа, Гц
    device: torch.device = torch.device("cpu")


# ---------------------------------------------------------------------------
# Признаки
# ---------------------------------------------------------------------------

class LogMelspec:
    """Log-mel спектрограмма: волна → «картинка» частоты × время.

    Вход:  (batch, samples) float32 в [-1, 1], 16 кГц.
    Выход: (batch, n_mels, frames); для окна 16 640 отсчётов это (batch, 40, 105).
    """

    def __init__(self, config: TaskConfig) -> None:
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.sample_rate,
            n_fft=N_FFT,
            win_length=WIN_LENGTH,
            hop_length=HOP_LENGTH,
            n_mels=config.n_mels,
            # остальные параметры по умолчанию: center=True, шкала mel 'htk', power=2.0
        ).to(config.device)

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        mel = self.melspec(batch)                              # (batch, 40, 105), мощность ≥ 0
        mel = mel.clamp_(min=MEL_CLAMP_MIN, max=MEL_CLAMP_MAX) # убираем нули перед логарифмом
        return torch.log(mel)                                  # натуральный логарифм


# ---------------------------------------------------------------------------
# Архитектура
# ---------------------------------------------------------------------------

class Attention(nn.Module):
    """Внимание по времени: взвешенное среднее выходов GRU.

    Для каждого шага времени маленькая сеть ставит оценку важности,
    softmax превращает оценки в веса (сумма = 1), результат — взвешенная сумма.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        # Имя `energy` и порядок слоёв важны: ключи attention.energy.0 / .2 в весах.
        self.energy = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),   # 32 → 32
            nn.Tanh(),
            nn.Linear(hidden_size, 1),             # 32 → 1: одна оценка на шаг
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # input: (batch, time=11, hidden=32)
        energy = self.energy(input)                 # (batch, 11, 1) — оценки важности
        alpha = torch.softmax(energy, dim=-2)       # (batch, 11, 1) — веса по времени, сумма 1
        return (input * alpha).sum(dim=-2)          # (batch, 32) — взвешенное среднее


class CRNN(nn.Module):
    """Свёрточно-рекуррентная сеть для wake-word.

    Формы тензоров для окна 1.04 с (hidden_size=32):
        вход log-mel         (batch, 40, 105)
        unsqueeze            (batch, 1, 40, 105)
        Conv2d               (batch, 8, 18, 11)
        Flatten(1, 2)        (batch, 144, 11)
        transpose            (batch, 11, 144)
        GRU                  (batch, 11, 32)
        Attention            (batch, 32)
        Linear               (batch, 2) — логиты
    """

    def __init__(self, config: TaskConfig) -> None:
        super().__init__()
        self.config = config

        # Свёртка + склейка осей «фильтры» и «частоты» в одну.
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=config.cnn_out_channels,
                kernel_size=config.kernel_size,
                stride=config.stride,
            ),
            nn.Flatten(start_dim=1, end_dim=2),
        )

        # Сколько частотных позиций остаётся после свёртки: (40 − 5) // 2 + 1 = 18.
        self.conv_out_frequency = (
            (config.n_mels - config.kernel_size[0]) // config.stride[0] + 1
        )

        # На каждый шаг времени GRU получает 18 частот × 8 фильтров = 144 числа.
        self.gru = nn.GRU(
            input_size=self.conv_out_frequency * config.cnn_out_channels,
            hidden_size=config.hidden_size,
            num_layers=config.gru_num_layers,
            dropout=0.1,                     # между слоями GRU, только при обучении
            bidirectional=config.bidirectional,
            batch_first=True,                # порядок осей: (batch, time, features)
        )

        self.attention = Attention(config.hidden_size)
        self.classifier = nn.Linear(config.hidden_size, config.num_classes)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """log-mel (batch, n_mels, frames) → логиты (batch, num_classes)."""
        input = input.unsqueeze(dim=1)                        # (batch, 1, 40, 105): канал для Conv2d
        conv_output = self.conv(input).transpose(-1, -2)      # (batch, 11, 144)
        gru_output, _ = self.gru(conv_output)                 # (batch, 11, 32); финальная память не нужна
        context_vector = self.attention(gru_output)           # (batch, 32)
        return self.classifier(context_vector)                # (batch, 2)


# ---------------------------------------------------------------------------
# Загрузка модели
# ---------------------------------------------------------------------------

def load_model(
    checkpoint_path: Path | str = CHECKPOINT_PATH,
    config: TaskConfig | None = None,
) -> CRNN:
    """Создаёт CRNN и загружает в неё обученные веса (state_dict).

    Архитектура должна точно совпадать с той, на которой обучали веса,
    иначе load_state_dict выдаст ошибку о несовпадении размеров.
    """
    config = config or TaskConfig(hidden_size=32)    # веса V_1 обучены с памятью GRU = 32
    crnn = CRNN(config)
    state_dict = torch.load(checkpoint_path, map_location=config.device)
    crnn.load_state_dict(state_dict)
    crnn.eval()                                      # режим инференса: выключает dropout
    return crnn


# Объекты уровня модуля создаются один раз при импорте (их используют app.py и wake.py).
config = TaskConfig(hidden_size=32)
model = load_model(CHECKPOINT_PATH, config)
melspec = LogMelspec(config)


# ---------------------------------------------------------------------------
# Инференс
# ---------------------------------------------------------------------------

def normalize_energy(audio: torch.Tensor, target_energy: float = config.target_energy) -> torch.Tensor:
    """Приводит L2-норму окна к target_energy и обрезает значения до [-1, 1].

    Так модель одинаково видит тихую и громкую речь.
    Внимание: на полностью нулевом окне норма = 0, результат будет nan
    (поведение сохранено как в исходной версии; см. WAKE_MODEL_ANALYSIS.md, раздел 8).
    """
    energy = torch.norm(audio)              # L2-норма: sqrt(сумма квадратов)
    alpha = target_energy / energy          # во сколько раз усилить/ослабить
    return (alpha * audio).clamp_(-1, 1)


@torch.inference_mode()
def get_proba(audio: torch.Tensor) -> float:
    """Вероятность того, что в окне звучит «АкылАй». Не стриминговая: считает окно целиком.

    Args:
        audio: 1D тензор float32, 16 кГц, обычно 16 640 отсчётов (13 чанков по 1280 = 1.04 с).

    Returns:
        Число от 0 до 1. Устройство срабатывает при значении ≥ 0.95 (config.THRESHOLD_WW в app).
    """
    tensor_audio = normalize_energy(audio)             # (16640,)
    mel = melspec(tensor_audio.unsqueeze(dim=0))       # (1, 40, 105)
    logits = model(mel)                                # (1, 2)
    probs = F.softmax(logits, dim=-1)                  # (1, 2), сумма по строке = 1
    return probs.squeeze()[WAKE_CLASS_INDEX].item()
