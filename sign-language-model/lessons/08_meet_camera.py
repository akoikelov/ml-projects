"""Урок 8. Виртуальная камера для Google Meet (и Zoom, Telegram, FaceTime): субтитры из букв ASL.

Скрипт читает настоящую камеру, распознаёт буквы той же моделью, что и 06_alphabet_live.py,
рисует на кадре скелет руки и набранный текст и отдаёт картинку в виртуальную камеру.
В Meet выбираешь камеру «OBS Virtual Camera», и собеседники видят тебя с субтитрами.

Один раз перед первым запуском:
    1. brew install --cask obs   (нужен OBS 30 или новее)
    2. Открыть OBS -> «Start Virtual Camera» -> «Stop Virtual Camera» -> разрешить системное расширение
       (Системные настройки -> Конфиденциальность и безопасность). Потом OBS можно закрыть.
    3. pip install pyvirtualcam
    4. Перезапустить браузер, чтобы Meet увидел новую камеру.

Запуск (из корня проекта):
    python lessons/08_meet_camera.py                 # камера 0, 1280x720
    python lessons/08_meet_camera.py --camera 1      # если камера 0 оказалась не той
    python lessons/08_meet_camera.py --test-image data/samples/victory.jpg   # проверка без камеры

Управление в окне «пульт» (окно должно быть активным):
    ПРОБЕЛ — пробел, BACKSPACE — стереть букву, C — очистить, P — пауза распознавания,
    S — показать/скрыть скелет руки для собеседников, Q — выход.

Нужно: models/alphabet_model.joblib и models/hand_landmarker.task.
J и Z (буквы с движением) здесь не распознаются: для них пока нет записанных клипов.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hand_features import full_features, normalize  # noqa: E402

ROOT = HERE.parent
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
               (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Speller:
    """Из урока 4: букву печатаем, когда её держат hold кадров; пауза space кадров даёт пробел."""

    def __init__(self, hold=12, min_conf=0.7, release=5, space=30):
        self.hold, self.min_conf, self.release, self.space = hold, min_conf, release, space
        self.text = ''
        self.candidate, self.count = None, 0
        self.last_typed = None
        self.empty = 0

    def update(self, label, conf):
        if label is None or label == 'NONE' or conf < self.min_conf:
            self.empty += 1
            if self.empty >= self.release:
                self.last_typed = None
                self.candidate, self.count = None, 0
            if self.empty == self.space and self.text and not self.text.endswith(' '):
                self.text += ' '
            return
        self.empty = 0
        if label == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = label, 1
        if self.count == self.hold and label != self.last_typed:
            self.text += label
            self.last_typed = label

    @property
    def progress(self):
        return min(self.count / self.hold, 1.0)


class Recognizer:
    """MediaPipe + модель букв. На вход — кадр как с камеры (не зеркальный)."""

    def __init__(self):
        bundle = joblib.load(ROOT / 'models' / 'alphabet_model.joblib')
        self.model, self.threshold = bundle['model'], bundle['threshold']
        self.detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(ROOT / 'models' / 'hand_landmarker.task')),
            running_mode=vision.RunningMode.VIDEO, num_hands=1))
        self.t0 = time.monotonic()
        self.last_ts = -1

    def __call__(self, frame):
        # Датасет записан на ЗЕРКАЛЬНОМ кадре (как в 06_collect_alphabet.py), поэтому распознаём тоже на зеркальном.
        mirrored = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB)
        ts = max(int((time.monotonic() - self.t0) * 1000), self.last_ts + 1)  # метки времени должны расти
        self.last_ts = ts
        result = self.detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        if not result.hand_landmarks:
            return None, None, 0.0
        pts = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
        side = result.handedness[0][0].category_name
        proba = self.model.predict_proba([full_features(normalize(pts, side))])[0]
        label, conf = self.model.classes_[proba.argmax()], float(proba.max())
        pts_unmirrored = pts.copy()
        pts_unmirrored[:, 0] = 1.0 - pts_unmirrored[:, 0]     # координаты для НЕзеркального кадра
        return pts_unmirrored, label, conf

    def close(self):
        self.detector.close()


def draw_skeleton(img, pts):
    h, w = img.shape[:2]
    xy = [(int(x * w), int(y * h)) for x, y, _ in pts]
    for a, b in CONNECTIONS:
        cv2.line(img, xy[a], xy[b], (255, 255, 255), 2, cv2.LINE_AA)
    for p in xy:
        cv2.circle(img, p, 3, (0, 200, 255), -1, cv2.LINE_AA)


def draw_text_fit(img, text, org, max_width, scale, color, thickness):
    """Рисует хвост текста, который помещается в max_width пикселей."""
    while text and cv2.getTextSize(text, FONT, scale, thickness)[0][0] > max_width:
        text = text[1:]
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def render_output(frame, pts, speller, show_skeleton, paused):
    """Кадр для собеседников: НЕ зеркальный, чтобы текст читался нормально."""
    out = frame.copy()
    h, w = out.shape[:2]
    s = h / 720                                    # масштаб интерфейса под разрешение
    if show_skeleton and pts is not None:
        draw_skeleton(out, pts)

    # текущая буква и полоска удержания — в правом верхнем углу
    if speller.candidate and not paused:
        x0 = w - int(170 * s)
        cv2.rectangle(out, (x0 - int(15 * s), int(15 * s)), (w - int(15 * s), int(150 * s)), (0, 0, 0), -1)
        cv2.putText(out, speller.candidate, (x0, int(110 * s)), FONT, 3 * s, (0, 255, 0), int(6 * s), cv2.LINE_AA)
        bar_w = int(130 * s)
        cv2.rectangle(out, (x0, int(125 * s)), (x0 + int(bar_w * speller.progress), int(138 * s)), (0, 255, 0), -1)
        cv2.rectangle(out, (x0, int(125 * s)), (x0 + bar_w, int(138 * s)), (255, 255, 255), 1)

    # полупрозрачная плашка субтитров снизу
    bar_h = int(90 * s)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.65, out, 0.35, 0)
    subtitle = speller.text + ('_' if not paused else '  [pause]')
    draw_text_fit(out, subtitle, (int(25 * s), h - int(28 * s)), w - int(50 * s), 1.6 * s, (255, 255, 255), int(3 * s))
    cv2.putText(out, 'ASL fingerspelling', (int(25 * s), h - bar_h + int(22 * s)), FONT, 0.5 * s,
                (170, 170, 170), 1, cv2.LINE_AA)
    return out


def render_console(frame, pts, label, conf, speller, show_skeleton, paused, cam_name):
    """Пульт только для тебя: зеркальный (как в зеркале), с подсказками и уверенностью модели."""
    view = cv2.flip(frame, 1)
    h, w = view.shape[:2]
    if pts is not None:
        mirrored = pts.copy(); mirrored[:, 0] = 1.0 - mirrored[:, 0]
        draw_skeleton(view, mirrored)
    view = cv2.resize(view, (w // 2, h // 2))
    h, w = view.shape[:2]
    cv2.rectangle(view, (0, 0), (w, 64), (0, 0, 0), -1)
    status = 'PAUSE' if paused else (f'{label} {conf:.0%}' if label else 'no hand')
    cv2.putText(view, f'model: {status}', (10, 24), FONT, 0.6, (0, 255, 0) if not paused else (0, 200, 255), 2)
    cv2.putText(view, f'-> {cam_name}   skeleton: {"on" if show_skeleton else "off"}', (10, 50), FONT, 0.5, (200, 200, 200), 1)
    cv2.rectangle(view, (0, h - 30), (w, h), (0, 0, 0), -1)
    cv2.putText(view, 'SPACE space  BKSP erase  C clear  P pause  S skeleton  Q quit',
                (10, h - 10), FONT, 0.42, (220, 220, 220), 1)
    return view


def handle_key(key, speller, state):
    """Возвращает False, если надо выйти."""
    if key == ord('q'):
        return False
    if key in (8, 127):
        speller.text = speller.text[:-1]
    elif key == ord('c'):
        speller.text = ''
    elif key == ord(' '):
        speller.text += ' '
    elif key == ord('p'):
        state['paused'] = not state['paused']
        speller.candidate, speller.count = None, 0
    elif key == ord('s'):
        state['skeleton'] = not state['skeleton']
    return True


def run_test_image(path, out_dir):
    """Проверка без камеры: прогоняем одно фото 20 раз (как 20 кадров) и сохраняем картинки."""
    frame = cv2.imread(str(path))
    if frame is None:
        sys.exit(f'Не могу прочитать {path}')
    frame = cv2.resize(frame, (1280, int(frame.shape[0] * 1280 / frame.shape[1])))
    rec = Recognizer()
    speller = Speller(min_conf=rec.threshold)
    for _ in range(20):
        pts, label, conf = rec(frame)
        speller.update(label, conf)
    rec.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = render_output(frame, pts, speller, True, False)
    con = render_console(frame, pts, label, conf, speller, True, False, 'OBS Virtual Camera')
    cv2.imwrite(str(out_dir / 'meet_output.png'), out)
    cv2.imwrite(str(out_dir / 'meet_console.png'), con)
    print(f'Распознано: {label} {conf:.0%}, текст: {speller.text!r}')
    print('Сохранено:', out_dir / 'meet_output.png', 'и', out_dir / 'meet_console.png')


def main():
    ap = argparse.ArgumentParser(description='Виртуальная камера с субтитрами ASL')
    ap.add_argument('--camera', type=int, default=0, help='номер настоящей камеры (по умолчанию 0)')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--test-image', type=Path, help='проверить на фото без камеры и виртуальной камеры')
    args = ap.parse_args()

    if args.test_image:
        run_test_image(args.test_image, ROOT / 'reports' / '08_meet_camera')
        return

    try:
        import pyvirtualcam
    except ImportError:
        sys.exit('Нет библиотеки pyvirtualcam: pip install pyvirtualcam')

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    ok, frame = cap.read()
    if not ok:
        sys.exit(f'Камера {args.camera} не открылась. Проверь доступ к камере для Терминала '
                 f'(Системные настройки -> Конфиденциальность -> Камера) или попробуй --camera 1.')

    rec = Recognizer()
    speller = Speller(min_conf=rec.threshold)
    state = {'paused': False, 'skeleton': True}

    try:
        cam = pyvirtualcam.Camera(width=args.width, height=args.height, fps=args.fps)  # ждёт кадры в RGB
    except RuntimeError as e:
        cap.release(); rec.close()
        sys.exit(f'Виртуальная камера не запустилась: {e}\n'
                 f'Поставь OBS (brew install --cask obs), один раз нажми в нём «Start Virtual Camera» '
                 f'и разреши системное расширение. Потом закрой OBS и запусти скрипт снова.')

    print(f'Виртуальная камера: {cam.device}. В Meet: Настройки -> Видео -> Камера -> {cam.device}.')
    print('Если в пульте видно не тебя, а сам пульт или чёрный экран, запусти с --camera 1.')
    with cam:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != args.width or frame.shape[0] != args.height:
                frame = cv2.resize(frame, (args.width, args.height))

            pts, label, conf = (None, None, 0.0) if state['paused'] else rec(frame)
            if not state['paused']:
                speller.update(label, conf)

            out = render_output(frame, pts, speller, state['skeleton'], state['paused'])
            cam.send(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))      # OpenCV хранит BGR, камера ждёт RGB
            cv2.imshow('ASL -> Meet (pult)', render_console(frame, pts, label, conf, speller,
                                                            state['skeleton'], state['paused'], cam.device))
            if not handle_key(cv2.waitKey(1) & 0xFF, speller, state):
                break
            cam.sleep_until_next_frame()

    cap.release()
    rec.close()
    cv2.destroyAllWindows()
    print('Текст:', speller.text)


if __name__ == '__main__':
    main()
