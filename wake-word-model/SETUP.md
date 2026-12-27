# Установка окружения (uv)

Зависимости описаны в `pyproject.toml`, точные версии всех пакетов (включая транзитивные) закреплены в `uv.lock`. Lock-файл универсальный: одни и те же версии ставятся на macOS (Apple Silicon и Intel), Linux и Windows.

Все команды запускаются из корня папки `wake-word-model`.

## 1. Установить uv и системные библиотеки (Mac)

```bash
brew install uv ffmpeg libsndfile
brew install portaudio          # только если нужен микрофон (группа device)
```

Без Homebrew: `curl -LsSf https://astral.sh/uv/install.sh | sh`.

## 2. Создать окружение

```bash
uv sync                          # Python 3.12 + основные зависимости + dev (Jupyter)
uv sync --extra device           # то же + PyAudio и код устройства (микрофон)
```

**PyAudio на Mac (Apple Silicon).** Главное правило: PortAudio должна быть той же архитектуры, что и Python из `.venv` (на M1/M2/M3 это `arm64`). Если на Mac стоят два Homebrew, `/usr/local` (Intel, x86_64, работает через Rosetta) и `/opt/homebrew` (arm64), а в `PATH` первым идёт `/usr/local/bin`, то `brew --prefix portaudio` отдаёт x86_64-библиотеку. Линковщик молча её пропускает, модуль `_portaudio*.so` собирается без PortAudio, и `import pyaudio` падает с `symbol not found ... '_PaMacCore_SetupChannelMap'` или `Could not import the PyAudio C module 'pyaudio._portaudio'`.

Проверка архитектур:

```bash
.venv/bin/python -c "import platform; print(platform.machine())"     # arm64
file "$(/opt/homebrew/bin/brew --prefix portaudio)"/lib/libportaudio.2.dylib   # должно быть arm64
otool -L .venv/lib/python3.12/site-packages/pyaudio/_portaudio*.so   # в списке должна быть libportaudio
```

Сборка под arm64 Homebrew (явно `/opt/homebrew/bin/brew`, а не `brew` из PATH):

```bash
/opt/homebrew/bin/brew update                 # если brew пишет "unsupported macOS version"
/opt/homebrew/bin/brew install portaudio
PA="$(/opt/homebrew/bin/brew --prefix portaudio)"
CFLAGS="-I$PA/include" LDFLAGS="-L$PA/lib" ARCHFLAGS="-arch arm64" \
  uv sync --extra device --no-binary-package pyaudio --reinstall-package pyaudio --no-cache
uv run python -c "import pyaudio; print(pyaudio.get_portaudio_version_text())"   # проверка
```

`--no-cache` нужен, чтобы uv не взял из кэша ранее собранное (сломанное) колесо. Те же флаги нужны при каждом следующем `uv sync --extra device` с переустановкой PyAudio.

**Рабочий вариант на этом Mac (проверено 2026-12-01).** Без arm64 Homebrew можно собрать PortAudio из исходников статически (тогда `.so` не зависит от Homebrew вообще):

```bash
mkdir -p .deps/src && cd .deps/src
curl -fsSL -o portaudio.tar.gz https://github.com/PortAudio/portaudio/archive/refs/tags/v19.7.0.tar.gz
tar xzf portaudio.tar.gz && cd portaudio-19.7.0
./configure --prefix="$PWD/../../portaudio" --disable-shared --enable-static --disable-mac-universal CFLAGS="-arch arm64 -O2"
sed -i '' 's/-Werror//g' Makefile   # новый clang иначе падает на pa_converters.c
make -j8 && make install && cd ../../..
PA="$PWD/.deps/portaudio"
CFLAGS="-I$PA/include" LDFLAGS="-L$PA/lib -framework CoreAudio -framework AudioToolbox -framework AudioUnit -framework CoreFoundation -framework CoreServices" \
  uv sync --extra device --no-binary-package pyaudio --reinstall-package pyaudio --no-cache
```

(`.deps/` добавлена в `.gitignore`.) После сборки `otool -L .venv/lib/python3.12/site-packages/pyaudio/_portaudio*.so` показывает CoreAudio/AudioToolbox и без libportaudio: PortAudio встроена статически, Homebrew для работы не нужен. Ожидаемый вывод проверки: `PortAudio V19.7.0-devel`.

Важно: обычный `uv sync` без `--extra device` удалит PyAudio. Для повторной установки нужна та же команда с `CFLAGS`/`LDFLAGS` (папка `.deps/portaudio` остаётся, пересобирать PortAudio не надо).

uv сам скачает Python 3.12 (версия задана в `.python-version`), создаст `.venv/` и поставит пакеты строго по `uv.lock`.

## 3. Ядро Jupyter и запуск

```bash
uv run python -m ipykernel install --user --name akylai-ww --display-name "Python (akylai-ww)"
uv run jupyter lab
```

В ноутбуке выберите ядро **Python (akylai-ww)**. В VS Code можно просто выбрать интерпретатор `.venv/bin/python`.

## 4. Проверка

```bash
uv run python - <<'PY'
import os, sys, torch, torchaudio
print("torch", torch.__version__, "| torchaudio", torchaudio.__version__)
print("MPS (GPU Apple):", torch.backends.mps.is_available())
sys.path.insert(0, "Akylai_SS_GRun_client"); os.chdir("Akylai_SS_GRun_client")
from wake_model.model import model
print("Модель загружена, параметров:", sum(p.numel() for p in model.parameters()))
PY
```

Ожидается: `параметров: 25387`.

## Работа с зависимостями

| Задача | Команда |
|---|---|
| Добавить библиотеку | `uv add <пакет>` |
| Добавить в dev-группу | `uv add --dev <пакет>` |
| Добавить в группу device | `uv add --optional device <пакет>` |
| Удалить | `uv remove <пакет>` |
| Обновить один пакет | `uv lock --upgrade-package <пакет>` и `uv sync` |
| Запустить скрипт | `uv run python src/train.py` |
| Экспорт в requirements.txt (Colab, сервер) | `uv export --no-dev --no-hashes -o requirements.txt` |

`pyproject.toml` и `uv.lock` коммитятся в git, `.venv/` — нет.

## Что где описано

| Секция `pyproject.toml` | Что внутри |
|---|---|
| `dependencies` | torch, torchaudio, soundfile, librosa, audiomentations, torch-audiomentations, pyroomacoustics, pandas, pyarrow, huggingface-hub, scikit-learn, matplotlib |
| `optional-dependencies.device` | pyaudio, requests, geocoder, pillow, opencv-python — микрофон и код устройства |
| `dependency-groups.dev` | jupyterlab, ipykernel, nbclient, nbformat — ставится по умолчанию |

## Частые проблемы

| Ошибка | Причина и решение |
|---|---|
| `ImportError: TorchCodec is required` при `torchaudio.load` | В torchaudio ≥ 2.9 загрузка идёт через `torchcodec`. Используйте `soundfile.read` (так сделано в ноутбуках) или `uv add torchcodec` + ffmpeg |
| `portaudio.h not found` при `uv sync --extra device` | `brew install portaudio`, затем снова `uv sync --extra device` |
| `symbol not found in flat namespace '_PaMacCore_SetupChannelMap'` или `Could not import the PyAudio C module 'pyaudio._portaudio'` | PyAudio слинкован с PortAudio другой архитектуры (часто x86_64 из Intel-Homebrew `/usr/local` при arm64-Python). Пересобрать под arm64 PortAudio, см. шаг 2 «PyAudio на Mac» |
| `sndfile library not found` | `brew install libsndfile` |
| `Mp3Compression` падает | Нужен ffmpeg (`brew install ffmpeg`) или `uv add lameenc` |
| Микрофон не пишет на Mac | Системные настройки → Конфиденциальность → Микрофон → разрешить Терминалу / VS Code / Jupyter |
| `FileNotFoundError: ./wake_model/akylay_kws_V_1.pth` | `model.py` ищет веса относительно текущей папки: запускайте из `Akylai_SS_GRun_client/` (ноутбуки делают это сами) |
| Ноутбук не видит пакеты | Выбрано не то ядро: нужно **Python (akylai-ww)** или `.venv/bin/python` |

## GPU

- Apple Silicon: `device = "mps" if torch.backends.mps.is_available() else "cpu"`. Модель маленькая (25 тыс. параметров), обучение на CPU тоже быстрое; MPS ускоряет в основном аугментации батчами (`torch-audiomentations`).
- NVIDIA (Linux/Colab): на Linux `uv sync` ставит CUDA-сборку torch автоматически.

## Старые файлы

Папка `env/` (requirements.txt, environment.yml) оставлена для совместимости и больше не поддерживается. Если нужен requirements.txt, генерируйте его из lock-файла командой `uv export`.
