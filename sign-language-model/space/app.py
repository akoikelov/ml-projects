"""Демо: дактильная азбука ASL (6 букв) с веб-камеры.

Тот же конвейер, что в уроках 3–4:
кадр -> MediaPipe HandLandmarker (21 точка) -> normalize -> k-NN -> Speller.
"""
from pathlib import Path

import cv2
import gradio as gr
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
bundle = joblib.load(ROOT / 'models' / 'letters_model.joblib')
model = bundle['model']
LETTERS = list(model.classes_)

# IMAGE-режим: каждый кадр обрабатывается отдельно, поэтому одного детектора
# хватает на всех посетителей (нет общих таймстемпов, как в VIDEO-режиме).
detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=str(ROOT / 'models' / 'hand_landmarker.task')),
    running_mode=vision.RunningMode.IMAGE, num_hands=1))

CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
               (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def normalize(points, side):
    """Запястье в начало координат, масштаб по ладони, левая рука -> правая.

    Зеркалирование делает признаки одинаковыми для отражённого и
    неотражённого кадра, поэтому неважно, зеркалит ли браузер камеру.
    """
    p = points - points[0]
    p = p / np.linalg.norm(p[9, :2])
    if side == 'Left':
        p[:, 0] *= -1
    return p.flatten()


class Speller:
    """Машина состояний из урока 4: держишь букву hold кадров -> она печатается."""

    def __init__(self, hold=8, min_conf=0.7, release=4, space=20):
        self.hold, self.min_conf, self.release, self.space = hold, min_conf, release, space
        self.text = ''
        self.candidate, self.count = None, 0
        self.last_typed = None
        self.empty = 0

    def update(self, label, conf):
        if label is None or conf < self.min_conf:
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


def predict(rgb):
    """Возвращает (точки 21x3 или None, буква, уверенность, все вероятности)."""
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not result.hand_landmarks:
        return None, None, 0.0, {}
    pts = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
    side = result.handedness[0][0].category_name
    proba = model.predict_proba([normalize(pts, side)])[0]
    best = int(proba.argmax())
    return pts, LETTERS[best], float(proba[best]), {l: float(p) for l, p in zip(LETTERS, proba)}


def draw(rgb, pts, label, conf, speller):
    img = rgb.copy()
    h, w = img.shape[:2]
    if pts is not None:
        xy = [(int(x * w), int(y * h)) for x, y, _ in pts]
        for a, b in CONNECTIONS:
            cv2.line(img, xy[a], xy[b], (255, 255, 255), 2)
        for x, y in xy:
            cv2.circle(img, (x, y), 4, (0, 200, 255), -1)
        cv2.putText(img, f'{label} {conf:.0%}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        # полоска удержания: заполнится -> буква напечатается
        cv2.rectangle(img, (10, 55), (10 + int(200 * speller.progress), 70), (0, 255, 0), -1)
        cv2.rectangle(img, (10, 55), (210, 70), (255, 255, 255), 1)
    return img


def on_frame(frame, speller):
    if frame is None:
        return gr.skip(), gr.skip(), gr.skip(), speller
    if speller is None:
        speller = Speller()
    pts, label, conf, proba = predict(frame)
    speller.update(label, conf)
    return draw(frame, pts, label, conf, speller), speller.text, proba, speller


def on_clear(speller):
    return '', Speller()


def on_photo(image):
    if image is None:
        return None, {}
    pts, label, conf, proba = predict(image)
    return draw(image, pts, label, conf, Speller()), proba


DESCRIPTION = f"""
# ASL fingerspelling: {', '.join(LETTERS)}

Учебный проект: распознавание букв дактильной азбуки ASL по 21 точке руки (MediaPipe) и k-NN.
Покажи одну из букв ниже и подержи ~1 секунду: она напечатается. Опусти руку на ~2 секунды, чтобы поставить пробел.

**Ограничения:** только 6 статичных букв, около 1200 примеров одного человека и одной камеры.
На другой руке, с другим светом или ракурсом точность будет ниже.
"""

with gr.Blocks(title='ASL fingerspelling demo') as demo:
    gr.Markdown(DESCRIPTION)
    speller = gr.State(None)
    with gr.Tab('Веб-камера'):
        with gr.Row():
            cam = gr.Image(sources=['webcam'], streaming=True, type='numpy', label='Камера')
            out = gr.Image(label='Что видит модель', type='numpy')
        with gr.Row():
            text = gr.Textbox(label='Напечатанный текст', interactive=False, scale=4)
            clear = gr.Button('Очистить', scale=1)
        proba = gr.Label(label='Вероятности', num_top_classes=len(LETTERS))
        cam.stream(on_frame, [cam, speller], [out, text, proba, speller],
                   stream_every=0.1, time_limit=300, concurrency_limit=4)
        clear.click(on_clear, speller, [text, speller])
    with gr.Tab('Фото'):
        with gr.Row():
            photo = gr.Image(sources=['upload', 'webcam'], type='numpy', label='Фото руки')
            photo_out = gr.Image(label='Результат')
        photo_proba = gr.Label(label='Вероятности', num_top_classes=len(LETTERS))
        photo.change(on_photo, photo, [photo_out, photo_proba])
    gr.Markdown('### Подсказки: как показывать буквы')
    gr.Gallery([(str(ROOT / 'reference' / f'{l}.png'), l) for l in LETTERS],
               columns=len(LETTERS), height='auto', allow_preview=False, show_label=False)
    gr.Markdown('Картинки: Wikimedia Commons, «Sign language X.svg», общественное достояние.')

if __name__ == '__main__':
    demo.launch(share=True)
