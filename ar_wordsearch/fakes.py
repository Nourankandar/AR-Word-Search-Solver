"""
fakes.py: نتائج وهمية لكل مرحلة، حتى يشتغل التطبيق كامل من أول يوم وكل واحد يشتغل لحاله.
المسؤول: مسؤول الدمج. لا تستعملوا شي من هالملف بالكود الحقيقي، ولا تعدّلوه.

كيف بيشتغل:
    - __main__.py والتوابع اللي بتحتاج ملف شخص تاني (مثلاً t2 بتحتاج downscale من t1) بتنادي dep().
    - dep() بتجرّب التابع الحقيقي. إذا رمى NotImplementedError (لسا ما انكتب) بتستعمل البديل من هون،
      وبتسجّل اسم الملف بـ USED، فبيظهر بأعلى الشاشة "FAKE: t2_grid, ...".
    - لما يخلص كل واحد مرحلته، اسمه بيختفي من السطر لحاله. ما في شي لازم تغيّروه.

البدائل بسيطة عمداً: الشبكة الوهمية هي المكان الحقيقي للورقة إذا كانت الصورة من assets/sample_*
(من sample_truth.json)، وإلا مستطيل ثابت بنص الصورة. والحروف والنتائج محفوظة مسبقاً (ورقة المثال).
"""

from __future__ import annotations

import argparse
import glob
import importlib
import json
import os
import time

import cv2 as cv
import numpy as np

from .contract import CELL, CellReading, Grid, State, WordResult

USED = set()          # أسماء الملفات اللي استعملنا بديلها الوهمي


def dep(module_name: str, attr: str):
    """تابع من ملف شخص تاني: الحقيقي إذا انكتب، وإلا البديل الوهمي اللي بنفس الاسم بهالملف.
    مثال (بـ t2_grid.py):  downscale = dep("t1_video", "downscale")
    """
    def call(*args, **kwargs):
        module = importlib.import_module(f"ar_wordsearch.{module_name}")
        try:
            return getattr(module, attr)(*args, **kwargs)
        except NotImplementedError:
            USED.add(module_name)
            return globals()[attr](*args, **kwargs)
    call.__name__ = attr
    call.__doc__ = f"{module_name}.{attr} (or the fake one while it is not written)"
    return call


def show(title: str, image: np.ndarray) -> None:
    """للـ demo بكل ملف: يعرض الصورة وينتظر مفتاح. (AR_NO_GUI=1 بيوقف العرض، للتجارب بدون شاشة)."""
    if os.environ.get("AR_NO_GUI"):
        return
    cv.namedWindow(title, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)   # نافذة بتتكبّر وبتتصغّر بالماوس
    h, w = image.shape[:2]
    fit = min(1.0, 960 / w, 540 / h)                                 # صغّرها إذا أكبر من 960x540 لتوسع بالشاشة
    cv.resizeWindow(title, int(w * fit), int(h * fit))
    cv.imshow(title, image)
    print(f"[{title}] press any key in the window to continue")
    cv.waitKey(0)
    cv.destroyWindow(title)


def run_demo(demo) -> None:
    """يشغّل الـ demo بكل ملف. إذا وصل لتابع لسا ما انكتب بيقول اسمه بدل الخطأ الطويل."""
    try:
        demo()
    except NotImplementedError as error:
        tb = error.__traceback__
        while tb.tb_next is not None:
            tb = tb.tb_next
        code = tb.tb_frame.f_code
        print(f"\nNot written yet: {getattr(code, 'co_qualname', code.co_name)}() in {os.path.basename(code.co_filename)} (line {code.co_firstlineno}). Write it, then run again.")


def asset(name: str) -> str:
    """مسار ملف من assets/ (من مجلد project)."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(here, "assets", name)


# شبكة 12 x 12 ثابتة فيها كلمات words.txt (من ورقة المثال sample_sheet.png)
FAKE_LETTERS = [
    "RETLIFXAMRLX", "YVMXBRMATRIX", "GGRTXFALWLVI", "BUVLEVREDEJT", "IARTIEEVOXCK", "NAQSGOMEKIOP",
    "CJIQTJALAPRS", "NORELWCWIQNC", "NVGIZOWFTZEC", "GDGIBXGXTERS", "UDDJBKMROLFP", "LVSSOJHLOJDC",
]
FAKE_ANSWERS = {   # word: (start, direction, length)
    "PIXEL": ((6, 9), (-1, 0), 5), "CAMERA": ((7, 6), (-1, 0), 6), "VISION": ((3, 5), (1, -1), 6),
    "CORNER": ((4, 10), (1, 0), 6), "MATRIX": ((1, 6), (0, 1), 6), "FILTER": ((0, 5), (0, -1), 6),
    "LEVEL": ((2, 7), (1, 0), 5),
}


# ------------------------------------------------------------------ بديل T1

def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m ar_wordsearch")
    p.add_argument("--source", default="0", help="0 = camera, or a video file, or a folder of images")
    p.add_argument("--words", default="words.txt")
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--debug", action="store_true")
    return p.parse_args(argv)


class FakeSource:
    def __init__(self, source, width=1280, height=720):
        self.files = None
        if os.path.isdir(source):
            self.files = sorted(glob.glob(os.path.join(source, "*.png")) + glob.glob(os.path.join(source, "*.jpg")))
            self.i = 0
        else:
            self.cap = cv.VideoCapture(int(source) if source.isdigit() else source)
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open the source: {source}")
            self.cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)

    def read(self):
        if self.files is not None:
            if self.i >= len(self.files):
                return None
            self.i += 1
            return cv.imread(self.files[self.i - 1])
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        if self.files is None:
            self.cap.release()


class FakeMeter:
    def __init__(self):
        self.t0, self.fps = time.perf_counter(), []

    def start_frame(self):
        self.t0 = time.perf_counter()

    def stage(self, name, seconds):
        pass

    def end_frame(self):
        self.fps.append(1 / max(time.perf_counter() - self.t0, 1e-6))
        return self.fps[-1]

    def report(self):
        return {"median_fps": float(np.median(self.fps)) if self.fps else 0.0, "stages_ms": {}}


def handle_key(key):
    return {ord("q"): "quit", 27: "quit", 32: "pause", ord("s"): "snapshot", ord("r"): "reset", ord("d"): "debug"}.get(key)


def save_snapshot(frame, folder="snapshots"):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, time.strftime("snap_%Y%m%d_%H%M%S.png"))
    cv.imwrite(path, frame)
    return path


def downscale(frame, target_width=640):
    scale = frame.shape[1] / target_width
    small = cv.resize(frame, (target_width, round(frame.shape[0] / scale)), interpolation=cv.INTER_AREA)
    return small, scale


def to_binary(small, use_clahe=True):
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY) if small.ndim == 3 else small
    binary = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 25, 10)
    return gray, binary


def load_words(path):
    with open(path, encoding="utf-8") as f:
        return [w.strip().upper() for w in f if w.strip()]


# ------------------------------------------------------------------ بديل T2

_truth = None


def _sample_corners(frame):
    """إذا الصورة من assets/sample_* نرجّع زواياها الحقيقية، وإلا None."""
    global _truth
    if _truth is None:
        try:
            with open(asset("sample_truth.json")) as f:
                data = json.load(f)
            _truth = (np.array(data["thumbs"], np.float32), [data["sample_frame"]] + data["video"])
        except (OSError, KeyError, ValueError):
            _truth = (np.zeros((0, 576), np.float32), [])
    thumbs, corners = _truth
    if frame.shape[:2] != (720, 1280) or len(thumbs) == 0:
        return None
    t = cv.resize(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), (32, 18), interpolation=cv.INTER_AREA).astype(np.float32).ravel()
    diffs = np.abs(thumbs - t).mean(axis=1)
    best = int(np.argmin(diffs))
    return np.float32(corners[best]) if diffs[best] < 6 else None


def make_warp(frame, corners, rows, cols):
    dst = np.float32([[0, 0], [cols * CELL, 0], [cols * CELL, rows * CELL], [0, rows * CELL]])
    H = cv.getPerspectiveTransform(np.float32(corners), dst)
    return cv.warpPerspective(frame, H, (cols * CELL, rows * CELL)), H, np.linalg.inv(H)


def cell_centers(rows, cols, H_inv):
    pts = np.float32([[(c + 0.5) * CELL, (r + 0.5) * CELL] for r in range(rows) for c in range(cols)])
    return cv.perspectiveTransform(pts.reshape(-1, 1, 2), H_inv).reshape(rows, cols, 2)


def detect_grid(frame, rows=12, cols=12):
    """مش كشف حقيقي: مكان الورقة من sample_truth.json لصور المثال، وإلا مستطيل ثابت بنص الصورة."""
    corners = _sample_corners(frame)
    if corners is None:
        h, w = frame.shape[:2]
        side = 0.75 * h
        x0, y0 = (w - side) / 2, (h - side) / 2
        corners = np.float32([[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]])
    warped, H, H_inv = make_warp(frame, corners, rows, cols)
    return Grid(corners, H, H_inv, rows, cols, warped, cell_centers(rows, cols, H_inv))


def rotate_grid(grid, k, frame):
    corners = np.roll(np.float32(grid.corners), -k, axis=0)
    rows, cols = (grid.cols, grid.rows) if k % 2 else (grid.rows, grid.cols)
    warped, H, H_inv = make_warp(frame, corners, rows, cols)
    return Grid(corners, H, H_inv, rows, cols, warped, cell_centers(rows, cols, H_inv))


# ------------------------------------------------------------------ بديل T3

def read_grid(grid, templates=None):
    return [[CellReading(FAKE_LETTERS[r % 12][c % 12], 0.9, [(FAKE_LETTERS[r % 12][c % 12], 0.9), ("?", 0.1), ("?", 0.05)])
             for c in range(grid.cols)] for r in range(grid.rows)]


def letters_of(readings):
    return [[x.letter for x in row] for row in readings]


def load_templates(folder="assets/templates"):
    return {}


def search_words(readings, words):
    out = []
    for w in words:
        if w in FAKE_ANSWERS:
            (r, c), (dr, dc), n = FAKE_ANSWERS[w]
            out.append(WordResult(w, True, False, (r, c), (dr, dc), [(r + i * dr, c + i * dc) for i in range(n)]))
        else:
            out.append(WordResult(w, False))
    return out


def choose_orientation(grid, frame, templates, words):
    """بدون تجريب اتجاهات: الشبكة كما هي، والحروف والنتائج الوهمية."""
    readings = dep("t3_read", "read_grid")(grid, templates)
    return grid, readings, dep("t3_search", "search_words")(readings, words)


# ------------------------------------------------------------------ بديل T4

class FakeStateMachine:
    """بديل T4: كشف كامل بكل صورة (بدون تتبع ولا تصويت)، وقراءة وبحث مرة وحدة لكل شبكة جديدة.
    نفس شكل StateMachine الحقيقي: StateMachine(templates, words).step(frame) -> dict.
    """

    def __init__(self, templates, words):
        self.templates, self.words = templates, words
        self.results, self.size, self.k, self.n = [], None, 0, 0

    def step(self, frame):
        self.n += 1
        grid = dep("t2_grid", "detect_grid")(frame)
        if grid is None:
            return {"state": State.SEARCH, "grid": None, "results": [], "occluded": None, "full_detection": True}
        if not self.results or self.size != (grid.rows, grid.cols):
            best, _, self.results = dep("t3_search", "choose_orientation")(grid, frame, self.templates, self.words)
            self.size = (grid.rows, grid.cols)
            self.k = next((k for k in range(4) if np.allclose(np.roll(grid.corners, -k, axis=0), best.corners)), 0)
        if self.k:
            grid = dep("t2_grid", "rotate_grid")(grid, self.k, frame)
        return {"state": State.TRACK, "grid": grid, "results": self.results, "occluded": None, "full_detection": True}

    def reset(self):
        self.results, self.size, self.k = [], None, 0

    def detection_ratio(self):
        return 1.0


# ------------------------------------------------------------------ بديل T5

def word_colors(n):
    base = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0), (0, 128, 255), (128, 0, 255), (0, 255, 128), (255, 128, 0)]
    return [base[i % len(base)] for i in range(n)]


def draw_lines(results, rows, cols, colors, occluded=None):
    canvas = np.zeros((rows * CELL, cols * CELL, 3), np.uint8)
    mask = np.zeros((rows * CELL, cols * CELL), np.uint8)
    for res, color in zip(results, colors):
        if res.found and res.cells:
            (r0, c0), (r1, c1) = res.cells[0], res.cells[-1]
            p0 = (int((c0 + 0.5) * CELL), int((r0 + 0.5) * CELL))
            p1 = (int((c1 + 0.5) * CELL), int((r1 + 0.5) * CELL))
            cv.line(canvas, p0, p1, color, 6)
            cv.line(mask, p0, p1, 255, 6)
    return canvas, mask


class PoseSmoother:
    def smooth(self, corners, alpha=0.6, jump=15.0):
        return np.float32(corners)

    def reset(self):
        pass


def project_overlay(frame, canvas, mask, H_inv, alpha=0.45):
    size = (frame.shape[1], frame.shape[0])
    c = cv.warpPerspective(canvas, H_inv, size)
    m = cv.warpPerspective(mask, H_inv, size)
    out = frame.copy()
    out[m > 0] = c[m > 0]
    return out


def draw_status_bar(frame, results, colors, state, fps):
    out = frame.copy()
    h = out.shape[0]
    cv.rectangle(out, (0, h - 36), (out.shape[1], h), (40, 40, 40), -1)
    text = " ".join(r.word + ("" if r.found else "(x)") for r in results)
    cv.putText(out, f"{state.value} | {fps:.0f} FPS | {text}", (10, h - 12), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return out


def draw_debug(frame, grid, readings):
    out = frame.copy()
    if grid is not None:
        cv.polylines(out, [np.int32(grid.corners)], True, (0, 255, 255), 2)
    return out