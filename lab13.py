import sys
import math
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QComboBox, QMessageBox, QFileDialog, QColorDialog
)
from PyQt6.QtGui import QImage, QPixmap, QColor
from PyQt6.QtCore import Qt

# Размер растрового холста.
W = 700
H = 520

# Цвета отрисовки (R, G, B).
COLOR_BG = (255, 255, 255)
COLOR_POLY = (30, 90, 220)       # исходный многоугольник
COLOR_WINDOW = (220, 40, 40)     # отсекающее окно
COLOR_RESULT = (0, 130, 60)      # контур результата отсечения

# Пример: невыпуклый многоугольник и выпуклое окно.
SAMPLE_POLY = [(120, 80), (330, 140), (560, 60), (640, 260), (470, 230),
               (520, 450), (260, 400), (90, 470), (180, 260)]
SAMPLE_WINDOW = [(200, 110), (500, 110), (560, 300), (430, 420), (230, 390),
                 (150, 250)]


def numpy_to_qpixmap(arr):
    arr = np.ascontiguousarray(arr.astype(np.uint8))
    h, w, _ = arr.shape
    qimg = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


def set_pixel(img, x, y, color):
    h, w = img.shape[:2]
    if 0 <= x < w and 0 <= y < h:
        img[y, x] = color


def draw_line(img, x1, y1, x2, y2, color):
    # Восьмисвязный алгоритм Брезенхэма с целочисленной функцией ошибки.
    x1, y1, x2, y2 = (int(round(v)) for v in (x1, y1, x2, y2))
    dx = x2 - x1
    dy = y2 - y1
    inc_x = 1 if dx > 0 else (-1 if dx < 0 else 0)
    inc_y = 1 if dy > 0 else (-1 if dy < 0 else 0)
    dx = abs(dx)
    dy = abs(dy)
    d = max(dx, dy)

    x_err = 0
    y_err = 0
    x = x1
    y = y1
    set_pixel(img, x, y, color)
    for _ in range(d):
        x_err += dx
        y_err += dy
        if x_err >= d:
            x += inc_x
            x_err -= d
        if y_err >= d:
            y += inc_y
            y_err -= d
        set_pixel(img, x, y, color)


def draw_polygon(img, pts, color, closed=True, thick=False):
    n = len(pts)
    if n == 0:
        return
    count = n if closed else n - 1
    for i in range(count):
        a = pts[i]
        b = pts[(i + 1) % n]
        draw_line(img, a[0], a[1], b[0], b[1], color)
        if thick:
            draw_line(img, a[0] + 1, a[1], b[0] + 1, b[1], color)
            draw_line(img, a[0], a[1] + 1, b[0], b[1] + 1, color)


def draw_marks(img, pts, color):
    # Маркеры вершин 5x5 пикселей.
    for x, y in pts:
        for j in range(-2, 3):
            for i in range(-2, 3):
                set_pixel(img, int(round(x)) + i, int(round(y)) + j, color)


# ------------------------------------------------------------
# Геометрия
# ------------------------------------------------------------

def signed_area(pts):
    s = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return s / 2.0


def side(a, b, p):
    # F(x,y) = (x2-x1)(y-y1) - (y2-y1)(x-x1): знак показывает, с какой
    # стороны от ориентированной прямой ab лежит точка p.
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def is_convex(pts):
    # Многоугольник выпуклый, если все повороты в одну сторону
    # и суммарный угол поворота равен 360 градусам.
    n = len(pts)
    if n < 3:
        return False
    sign = 0
    total = 0.0
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        c = pts[(i + 2) % n]
        cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if cr != 0:
            s = 1 if cr > 0 else -1
            if sign == 0:
                sign = s
            elif s != sign:
                return False
        ang = (math.atan2(c[1] - b[1], c[0] - b[0]) -
               math.atan2(b[1] - a[1], b[0] - a[0]))
        while ang > math.pi:
            ang -= 2 * math.pi
        while ang < -math.pi:
            ang += 2 * math.pi
        total += ang
    return sign != 0 and abs(abs(total) - 2 * math.pi) < 1e-6


def intersect(p1, p2, a, b):
    # Точка пересечения отрезка p1p2 с прямой ab (параметрически).
    f1 = side(a, b, p1)
    f2 = side(a, b, p2)
    t = f1 / (f1 - f2)
    return (p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t)


def clip_polygon(poly, window):
    # Алгоритм Сазерленда-Ходжмана: многоугольник по очереди отсекается
    # полуплоскостями, соответствующими рёбрам выпуклого окна.
    # Внутренняя область окна лежит по ту же сторону, что и знак площади.
    orient = 1 if signed_area(window) > 0 else -1
    result = [tuple(map(float, p)) for p in poly]

    for k in range(len(window)):
        a = window[k]
        b = window[(k + 1) % len(window)]

        def visible(p):
            return orient * side(a, b, p) >= 0

        src = result
        result = []
        if not src:
            break
        prev = src[-1]
        for cur in src:
            if visible(cur):
                if not visible(prev):
                    result.append(intersect(prev, cur, a, b))
                result.append(cur)
            elif visible(prev):
                result.append(intersect(prev, cur, a, b))
            prev = cur
    return result


# ------------------------------------------------------------
# Закрашивание многоугольника
# ------------------------------------------------------------

def fill_polygon(img, pts, color):
    # Построчное заполнение (алгоритм "XY"). Для каждой горизонтали
    # считаются x-координаты пересечения с рёбрами, список сортируется
    # и закрашиваются промежутки (x0,x1), (x2,x3), ...
    # Горизонтальные рёбра игнорируются, верхний конец ребра не учитывается.
    n = len(pts)
    if n < 3:
        return
    h, w = img.shape[:2]

    edges = []
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        if y1 == y2:
            continue
        if y1 > y2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        edges.append((x1, y1, x2, y2))

    y_min = max(int(math.floor(min(p[1] for p in pts))), 0)
    y_max = min(int(math.ceil(max(p[1] for p in pts))), h - 1)

    for y in range(y_min, y_max + 1):
        xs = []
        for x1, y1, x2, y2 in edges:
            if y1 < y <= y2:
                xs.append(x1 + (x2 - x1) * (y - y1) / (y2 - y1))
        xs.sort()
        for i in range(0, len(xs) - 1, 2):
            xa = max(int(math.ceil(xs[i] - 1e-9)), 0)
            xb = min(int(math.floor(xs[i + 1] + 1e-9)), w - 1)
            if xa <= xb:
                img[y, xa:xb + 1] = color


# ------------------------------------------------------------
# Графический интерфейс
# ------------------------------------------------------------

class Canvas(QLabel):
    def __init__(self, on_click):
        super().__init__()
        self.on_click = on_click
        self.setFixedSize(W, H)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setStyleSheet("QLabel { border: 1px solid #888; }")

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            x = int(pos.x())
            y = int(pos.y())
            if 0 <= x < W and 0 <= y < H:
                self.on_click(x, y)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ЛР №13 — Отсечение и закрашивание многоугольников")

        self.poly = []
        self.window = []
        self.clipped = None
        self.filled = False
        self.fill_color = (255, 200, 0)
        self.image = None

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        top = QHBoxLayout()
        top.addWidget(QLabel("Задавать вершины:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["Многоугольник", "Окно (отсекатель)"])
        top.addWidget(self.combo_mode)

        self.btn_undo = QPushButton("Удалить последнюю")
        self.btn_clear = QPushButton("Очистить")
        self.btn_sample = QPushButton("Пример")
        top.addWidget(self.btn_undo)
        top.addWidget(self.btn_clear)
        top.addWidget(self.btn_sample)
        top.addStretch(1)
        root.addLayout(top)

        mid = QHBoxLayout()
        self.btn_clip = QPushButton("Отсечь")
        self.btn_color = QPushButton("Цвет заливки")
        self.btn_fill = QPushButton("Залить")
        self.btn_save = QPushButton("Сохранить")
        mid.addWidget(self.btn_clip)
        mid.addWidget(self.btn_color)
        mid.addWidget(self.btn_fill)
        mid.addWidget(self.btn_save)
        self.lbl_info = QLabel("")
        mid.addWidget(self.lbl_info, 1)
        root.addLayout(mid)

        self.canvas = Canvas(self.on_canvas_click)
        root.addWidget(self.canvas)

        self.btn_undo.clicked.connect(self.on_undo)
        self.btn_clear.clicked.connect(self.on_clear)
        self.btn_sample.clicked.connect(self.on_sample)
        self.btn_clip.clicked.connect(self.on_clip)
        self.btn_color.clicked.connect(self.on_color)
        self.btn_fill.clicked.connect(self.on_fill)
        self.btn_save.clicked.connect(self.on_save)

        self.redraw()

    def reset_result(self):
        self.clipped = None
        self.filled = False

    def current_list(self):
        if self.combo_mode.currentIndex() == 0:
            return self.poly
        return self.window

    def on_canvas_click(self, x, y):
        self.current_list().append((x, y))
        self.reset_result()
        self.redraw()

    def on_undo(self):
        lst = self.current_list()
        if lst:
            lst.pop()
            self.reset_result()
            self.redraw()

    def on_clear(self):
        self.poly = []
        self.window = []
        self.reset_result()
        self.lbl_info.setText("")
        self.redraw()

    def on_sample(self):
        self.poly = list(SAMPLE_POLY)
        self.window = list(SAMPLE_WINDOW)
        self.reset_result()
        self.lbl_info.setText("")
        self.redraw()

    def on_color(self):
        c = QColorDialog.getColor(QColor(*self.fill_color), self, "Цвет заливки")
        if c.isValid():
            self.fill_color = (c.red(), c.green(), c.blue())
            self.redraw()

    def on_clip(self):
        if len(self.poly) < 3:
            QMessageBox.warning(self, "Внимание",
                                "Многоугольник должен иметь не менее 3 вершин")
            return
        if len(self.window) < 3:
            QMessageBox.warning(self, "Внимание",
                                "Окно должно иметь не менее 3 вершин")
            return
        if not is_convex(self.window):
            QMessageBox.warning(self, "Ошибка",
                                "Отсекающее окно должно быть выпуклым "
                                "многоугольником")
            return

        res = clip_polygon(self.poly, self.window)
        self.filled = False
        if len(res) < 3:
            self.clipped = None
            self.lbl_info.setText("Многоугольник целиком вне окна")
            self.redraw()
            QMessageBox.information(self, "Результат",
                                    "Многоугольник целиком лежит вне окна")
            return
        self.clipped = res
        self.lbl_info.setText(f"Вершин в результате отсечения: {len(res)}")
        self.redraw()

    def on_fill(self):
        if self.clipped is None:
            QMessageBox.warning(self, "Внимание",
                                "Сначала выполните отсечение")
            return
        self.filled = True
        self.redraw()

    def redraw(self):
        img = np.full((H, W, 3), COLOR_BG, dtype=np.uint8)

        if self.filled and self.clipped is not None:
            fill_polygon(img, self.clipped, self.fill_color)

        draw_polygon(img, self.poly, COLOR_POLY, closed=len(self.poly) >= 3)
        draw_polygon(img, self.window, COLOR_WINDOW,
                     closed=len(self.window) >= 3)
        draw_marks(img, self.poly, COLOR_POLY)
        draw_marks(img, self.window, COLOR_WINDOW)

        if self.clipped is not None:
            draw_polygon(img, self.clipped, COLOR_RESULT, thick=True)

        self.image = img
        self.canvas.setPixmap(numpy_to_qpixmap(img))

    def on_save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить результат", "result.png",
            "PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp)"
        )
        if not path:
            return
        if not numpy_to_qpixmap(self.image).save(path):
            QMessageBox.critical(self, "Ошибка",
                                 "Не удалось сохранить изображение")


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
