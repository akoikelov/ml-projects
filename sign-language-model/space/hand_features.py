"""Общие функции признаков для урока 6 и live-скрипта.

Один и тот же код импортируется и в ноутбуке, и в скрипте для камеры.
Так обработка при обучении и при распознавании гарантированно одинаковая.
"""
import numpy as np

# Номера точек MediaPipe
WRIST = 0
FINGERS = {                      # цепочки точек каждого пальца, от запястья к кончику
    'thumb':  [0, 1, 2, 3, 4],
    'index':  [0, 5, 6, 7, 8],
    'middle': [0, 9, 10, 11, 12],
    'ring':   [0, 13, 14, 15, 16],
    'pinky':  [0, 17, 18, 19, 20],
}
TIPS = [4, 8, 12, 16, 20]


# ---------- поза: нормализация из урока 2 ----------

def normalize(points, side):
    """(21, 3) сырые точки -> 63 числа. Запястье в ноль, делим на размер ладони, левую руку отражаем."""
    p = np.asarray(points, dtype=np.float64) - points[0]
    p = p / np.linalg.norm(p[9, :2])
    if side == 'Left':
        p[:, 0] *= -1
    return p.flatten()


# ---------- новые признаки ----------

def joint_angle(a, b, c):
    """Угол в точке b между отрезками b->a и b->c, в градусах. 180 = палец прямой."""
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def finger_angles(p):
    """15 углов: по 3 сустава на каждый из 5 пальцев."""
    out = []
    for chain in FINGERS.values():
        for i in range(1, 4):
            out.append(joint_angle(p[chain[i - 1]], p[chain[i]], p[chain[i + 1]]))
    return np.array(out)


def tip_distances(p):
    """10 расстояний между кончиками всех пар пальцев."""
    out = []
    for i in range(len(TIPS)):
        for j in range(i + 1, len(TIPS)):
            out.append(np.linalg.norm(p[TIPS[i]] - p[TIPS[j]]))
    return np.array(out)


def thumb_position(p):
    """6 расстояний от кончика большого пальца до суставов указательного, среднего и безымянного.
    Именно этим отличаются M, N, S, T, A, E: куда спрятан большой палец."""
    return np.array([np.linalg.norm(p[4] - p[k]) for k in (5, 6, 9, 10, 13, 14)])


def orientation(p):
    """7 чисел о повороте руки: куда смотрит ладонь и пальцы. Отличает G/H от P/Q и т.п."""
    palm = p[9, :2] - p[0, :2]
    palm = palm / (np.linalg.norm(palm) + 1e-9)            # направление ладони в кадре (2 числа)
    index = p[8, :2] - p[5, :2]
    index = index / (np.linalg.norm(index) + 1e-9)          # куда смотрит указательный (2 числа)
    normal = np.cross(p[5] - p[0], p[17] - p[0])
    normal = normal / (np.linalg.norm(normal) + 1e-9)       # перпендикуляр к ладони (3 числа)
    return np.concatenate([palm, index, normal])


ENGINEERED_NAMES = (
    [f'angle_{f}_{j}' for f in FINGERS for j in (1, 2, 3)]
    + [f'dist_{a}_{b}' for i, a in enumerate(TIPS) for b in TIPS[i + 1:]]
    + [f'thumb_to_{k}' for k in (5, 6, 9, 10, 13, 14)]
    + ['palm_dx', 'palm_dy', 'index_dx', 'index_dy', 'normal_x', 'normal_y', 'normal_z']
)


def engineered(flat63):
    """63 нормализованных числа -> 38 новых признаков."""
    p = np.asarray(flat63, dtype=np.float64).reshape(21, 3)
    return np.concatenate([finger_angles(p), tip_distances(p), thumb_position(p), orientation(p)])


def full_features(flat63):
    """63 исходных + 38 новых = 101 признак."""
    return np.concatenate([np.asarray(flat63, dtype=np.float64), engineered(flat63)])


def full_features_table(X63):
    return np.array([full_features(x) for x in X63])


# ---------- движение: обработка клипа из урока 5 ----------

def palm_size(frame):
    return np.linalg.norm(frame[9, :2] - frame[0, :2])


def _interp_columns(flat, src, dst):
    return np.stack([np.interp(dst, src, flat[:, j]) for j in range(flat.shape[1])], axis=1)


def motion_features(points, side, T=32, threshold=0.1):
    """Клип (N, 21, 3) с NaN -> строка признаков. Те же шаги, что в уроке 5."""
    flat = points.reshape(len(points), -1)
    ok = ~np.isnan(flat).any(axis=1)
    if ok.sum() < 2:
        return None
    idx = np.arange(len(flat))
    pts = _interp_columns(flat[ok], idx[ok], idx).reshape(points.shape)
    size = np.median([palm_size(f) for f in pts])
    pts = (pts - pts[0, 0]) / size
    if side == 'Left':
        pts[..., 0] *= -1
    speed = np.concatenate([[0], np.linalg.norm(np.diff(pts[:, 0, :2], axis=0), axis=1)])
    speed = np.convolve(speed, np.ones(5) / 5, mode='same')
    moving = np.where(speed > threshold)[0]
    if len(moving) >= 3:
        pts = pts[max(moving[0] - 2, 0):min(moving[-1] + 3, len(pts))]
    flat = pts.reshape(len(pts), -1)
    return _interp_columns(flat, np.linspace(0, 1, len(pts)), np.linspace(0, 1, T)).flatten()
