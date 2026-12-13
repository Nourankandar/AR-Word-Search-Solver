"""
test_data.py: بيانات تجريبية مشتركة لكل ملفات الاختبار (لا تحتاج كاميرا ولا ورقة مطبوعة).

يصنع ورقة Word Search صناعية نعرف عنها كل شي (الحروف، ومواضع الكلمات، والزوايا الحقيقية، والـ Homography)،
ثم يحطها على خلفية بأي دوران وإمالة ومسافة، ويصنع منها فيديو متحرك، ويضيف يد أو Blur أو ضجيج.
فكل شخص يقدر يختبر جزءه لحاله بدون ما ينطر الباقين.

التشغيل من مجلد project:  python tests/test_p2_grid.py   (أو من داخل tests، أو pytest tests)

الاستعمال:
    from test_data import make_puzzle, make_frame, make_video, find_fonts
    puzzle = make_puzzle(rows=12, cols=12, seed=1)
    frame, truth = make_frame(puzzle, angle=20, tilt=0.15, scale=0.8)
    truth["corners"]  -> (4, 2) الزوايا الحقيقية للحد الداخلي للإطار بالصورة
    truth["H"]        -> (3, 3) من الصورة إلى الشبكة المستقيمة (حجم الخلية 64)
"""

from __future__ import annotations

import glob
import os

import cv2 as cv
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:          # بدون Pillow نرسم بخطوط OpenCV (Hershey)
    Image = None

CELL = 64
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIRECTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
DEFAULT_WORDS = ["PIXEL", "CAMERA", "VISION", "CORNER", "MATRIX", "FILTER", "LEVEL"]

_FONT_NAMES = [
    # Windows
    "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/verdanab.ttf", "C:/Windows/Fonts/tahomabd.ttf",
    "C:/Windows/Fonts/calibrib.ttf", "C:/Windows/Fonts/courbd.ttf", "C:/Windows/Fonts/georgiab.ttf",
    # macOS
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
    "/System/Library/Fonts/Supplemental/Tahoma Bold.ttf", "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]


def find_fonts(limit: int = 6) -> list:
    """مسارات خطوط TTF عريضة موجودة على الجهاز (لرسم الأوراق ولقوالب P3)."""
    found = [path for path in _FONT_NAMES if os.path.exists(path)]
    if len(found) < limit:
        for path in sorted(glob.glob("/usr/share/fonts/**/*Bold.ttf", recursive=True)):
            if path not in found and "Italic" not in path:
                found.append(path)
            if len(found) >= limit:
                break
    return found[:limit]


# -------------------------------------------------------------------------------------
# الحروف والكلمات
# -------------------------------------------------------------------------------------

def make_puzzle(rows: int = 12, cols: int = 12, words=None, seed: int = 0, repeat_word: bool = True) -> dict:
    """شبكة حروف فيها الكلمات بالاتجاهات الثمانية.
    الخرج: {'letters': [[...]], 'rows', 'cols', 'words': [...], 'answers': {word: [cells, ...]}, 'missing': 'ZEBRA'}
    answers فيها كل مواضع الكلمة (الكلمة المكررة لها موضعان، والـ Palindrome موضع واحد).
    """
    rng = np.random.default_rng(seed)
    words = list(words or DEFAULT_WORDS)
    grid = [[None] * cols for _ in range(rows)]
    answers = {}
    to_place = list(words) + ([words[0]] if repeat_word else [])
    for word in to_place:
        for _ in range(2000):
            dr, dc = DIRECTIONS[rng.integers(8)]
            r, c = int(rng.integers(rows)), int(rng.integers(cols))
            cells = [(r + i * dr, c + i * dc) for i in range(len(word))]
            if not all(0 <= a < rows and 0 <= b < cols for a, b in cells):
                continue
            if all(grid[a][b] in (None, ch) for (a, b), ch in zip(cells, word)):
                if any(sorted(cells) == sorted(old) for old in answers.get(word, [])):
                    continue
                for (a, b), ch in zip(cells, word):
                    grid[a][b] = ch
                answers.setdefault(word, []).append(cells)
                break
        else:
            raise RuntimeError(f"could not place {word}")
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] is None:
                grid[r][c] = ALPHABET[rng.integers(26)]
    # تأكد أن الكلمات ما ظهرت صدفة بمكان زيادة
    from_search = {w: _all_positions(grid, w) for w in words}
    for w in words:
        answers[w] = from_search[w]
    missing = "ZEBRA"
    while _all_positions(grid, missing):
        missing += "Q"
    return {"letters": grid, "rows": rows, "cols": cols, "words": words, "answers": answers, "missing": missing}


def _all_positions(grid, word):
    rows, cols = len(grid), len(grid[0])
    found = []
    for r in range(rows):
        for c in range(cols):
            for dr, dc in DIRECTIONS:
                cells = [(r + i * dr, c + i * dc) for i in range(len(word))]
                if all(0 <= a < rows and 0 <= b < cols and grid[a][b] == ch for (a, b), ch in zip(cells, word)):
                    if not any(sorted(cells) == sorted(old) for old in found):
                        found.append(cells)
    return found


# -------------------------------------------------------------------------------------
# رسم الحروف
# -------------------------------------------------------------------------------------

_font_cache = {}


def render_letter(letter: str, size: int = CELL, font_path=None, scale: float = 0.62) -> np.ndarray:
    """خلية بيضاء (size, size) فيها حرف أسود بالوسط. الخرج: رمادي uint8."""
    if Image is not None and font_path:
        key = (font_path, size, scale)
        if key not in _font_cache:
            _font_cache[key] = ImageFont.truetype(font_path, int(size * scale))
        img = Image.new("L", (size, size), 255)
        draw = ImageDraw.Draw(img)
        box = draw.textbbox((0, 0), letter, font=_font_cache[key])
        x = (size - (box[2] - box[0])) / 2 - box[0]
        y = (size - (box[3] - box[1])) / 2 - box[1]
        draw.text((x, y), letter, fill=0, font=_font_cache[key])
        return np.array(img)
    img = np.full((size, size), 255, np.uint8)
    font, thick = cv.FONT_HERSHEY_DUPLEX, max(2, size // 22)
    fs = size / 40.0
    (w, h), _ = cv.getTextSize(letter, font, fs, thick)
    cv.putText(img, letter, ((size - w) // 2, (size + h) // 2), font, fs, 0, thick, cv.LINE_AA)
    return img


def render_warped(letters, cell: int = CELL, font_path=None) -> np.ndarray:
    """الشبكة المستقيمة الصحيحة تماماً (كأنها خرج warpPerspective مثالي). الخرج: BGR (rows*cell, cols*cell, 3)."""
    rows, cols = len(letters), len(letters[0])
    out = np.full((rows * cell, cols * cell), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            out[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = render_letter(letters[r][c], cell, font_path)
    return cv.cvtColor(out, cv.COLOR_GRAY2BGR)


def render_sheet(puzzle: dict, cell: int = 60, font_path=None, frame_thickness: int = 10, title: bool = True):
    """الورقة كاملة: عنوان فوق، وإطار أسود سميك حول الشبكة، وقائمة كلمات تحت (يجب تجاهلها).
    الخرج: (sheet BGR, inner_corners (4, 2) بإحداثيات الورقة: الحد الداخلي للإطار).
    """
    rows, cols = puzzle["rows"], puzzle["cols"]
    if font_path is None:
        fonts = find_fonts(1)
        font_path = fonts[0] if fonts else None
    grid_w, grid_h = cols * cell, rows * cell
    pad, top, bottom = 70, 150 if title else 70, 200
    sheet = np.full((grid_h + top + bottom, grid_w + 2 * pad), 255, np.uint8)
    x0, y0 = pad, top
    sheet[y0:y0 + grid_h, x0:x0 + grid_w] = cv.cvtColor(render_warped(puzzle["letters"], cell, font_path), cv.COLOR_BGR2GRAY)
    t = frame_thickness
    cv.rectangle(sheet, (x0 - t, y0 - t), (x0 + grid_w + t - 1, y0 + grid_h + t - 1), 0, -1)
    sheet[y0:y0 + grid_h, x0:x0 + grid_w] = cv.cvtColor(render_warped(puzzle["letters"], cell, font_path), cv.COLOR_BGR2GRAY)
    if title:
        cv.putText(sheet, "WORD SEARCH", (x0, 90), cv.FONT_HERSHEY_DUPLEX, 2.0, 0, 4, cv.LINE_AA)
    words = "   ".join(puzzle["words"])
    cv.putText(sheet, words[: grid_w // 22], (x0, y0 + grid_h + 80), cv.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2, cv.LINE_AA)
    inner = np.float32([[x0, y0], [x0 + grid_w, y0], [x0 + grid_w, y0 + grid_h], [x0, y0 + grid_h]])
    return cv.cvtColor(sheet, cv.COLOR_GRAY2BGR), inner


# -------------------------------------------------------------------------------------
# وضع الورقة أمام "الكاميرا"
# -------------------------------------------------------------------------------------

def background(width: int = 1280, height: int = 720, seed: int = 0, kind: str = "desk") -> np.ndarray:
    """خلفية طاولة خشبية تقريباً مع ضجيج."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, width)[None, :]
    y = np.linspace(0, 1, height)[:, None]
    base = np.dstack([60 + 40 * x + 0 * y, 90 + 30 * y + 0 * x, 120 + 40 * x * y]).astype(np.float32)
    stripes = 12 * np.sin(np.linspace(0, 60, height))[:, None, None]
    img = base + stripes + rng.normal(0, 6, (height, width, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def pose_quad(sheet_shape, center=(640, 360), scale=0.8, angle=0.0, tilt=0.0, frame_size=(1280, 720)):
    """رباعي الورقة بالصورة: scale نسبة ارتفاع الورقة من ارتفاع الصورة، angle دوران بالدرجات، tilt إمالة (0 إلى 0.4)."""
    h, w = sheet_shape[:2]
    H = frame_size[1] * scale
    W = H * w / h
    top = (1 - tilt) * W / 2
    quad = np.float32([[-top, -H / 2], [top, -H / 2], [W / 2, H / 2], [-W / 2, H / 2]])
    a = np.deg2rad(angle)
    rot = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return quad @ rot.T + np.float32(center)


def make_frame(puzzle: dict, center=(640, 360), scale=0.8, angle=0.0, tilt=0.0, seed=0, sheet=None,
               light=1.0, shadow=False, noise=0.0, blur=0, frame_size=(1280, 720), font_path=None):
    """صورة كاميرا صناعية 1280x720.
    الخرج: (frame BGR, truth) و truth فيه:
        corners (4, 2)  الحد الداخلي لإطار الشبكة بالصورة (أعلى يسار، أعلى يمين، أسفل يمين، أسفل يسار بالنسبة للورقة)
        H (3, 3)        من الصورة إلى الشبكة المستقيمة بحجم خلية 64
        H_inv (3, 3)    بالعكس
        centers (rows, cols, 2) مراكز الخلايا الحقيقية بالصورة
        letters, rows, cols
    """
    if sheet is None:
        sheet, inner = render_sheet(puzzle, font_path=font_path)
    else:
        sheet, inner = sheet
    h, w = sheet.shape[:2]
    quad = pose_quad(sheet.shape, center, scale, angle, tilt, frame_size)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv.getPerspectiveTransform(src, quad)
    frame = background(*frame_size, seed=seed)
    warped = cv.warpPerspective(sheet, M, frame_size, flags=cv.INTER_LINEAR)
    mask = cv.warpPerspective(np.full((h, w), 255, np.uint8), M, frame_size)
    frame[mask > 0] = warped[mask > 0]
    if light != 1.0 or shadow:
        gain = np.full(frame.shape[:2], light, np.float32)
        if shadow:
            gain *= np.clip(0.45 + np.linspace(0, 1.1, frame_size[0])[None, :], 0, 1)
        frame = np.clip(frame * gain[..., None], 0, 255).astype(np.uint8)
    if blur:
        k = np.zeros((blur, blur), np.float32)
        k[blur // 2, :] = 1.0 / blur
        frame = cv.filter2D(frame, -1, k)
    if noise:
        rng = np.random.default_rng(seed + 7)
        frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    corners = cv.perspectiveTransform(inner.reshape(-1, 1, 2), M).reshape(4, 2)
    rows, cols = puzzle["rows"], puzzle["cols"]
    dst = np.float32([[0, 0], [cols * CELL, 0], [cols * CELL, rows * CELL], [0, rows * CELL]])
    H = cv.getPerspectiveTransform(corners.astype(np.float32), dst)
    H_inv = np.linalg.inv(H)
    grid_pts = np.float32([[(c + 0.5) * CELL, (r + 0.5) * CELL] for r in range(rows) for c in range(cols)])
    centers = cv.perspectiveTransform(grid_pts.reshape(-1, 1, 2), H_inv).reshape(rows, cols, 2)
    truth = {"corners": corners.astype(np.float32), "H": H, "H_inv": H_inv, "centers": centers,
             "letters": puzzle["letters"], "rows": rows, "cols": cols}
    return frame, truth


def add_hand(frame: np.ndarray, center, axes=(110, 190), angle=-20) -> np.ndarray:
    """يد صناعية (شكل بيضوي بلون البشرة مع أصابع) فوق جزء من الورقة."""
    out = frame.copy()
    cx, cy = int(center[0]), int(center[1])
    skin = (120, 160, 215)
    cv.ellipse(out, (cx, cy), axes, angle, 0, 360, skin, -1, cv.LINE_AA)
    for i in range(4):
        fx = cx - 70 + i * 45
        cv.ellipse(out, (fx, cy - axes[1] + 20), (18, 70), angle, 0, 360, skin, -1, cv.LINE_AA)
    return out


def text_page(seed: int = 0, frame_size=(1280, 720)) -> np.ndarray:
    """صورة فيها صفحة نص عادية داخل إطار (لا يجب أن تُعتبر شبكة)."""
    rng = np.random.default_rng(seed)
    page = np.full((900, 700), 255, np.uint8)
    cv.rectangle(page, (30, 30), (670, 870), 0, 8)
    y = 90
    while y < 840:
        words, x = [], 60
        while x < 600:
            n = int(rng.integers(2, 9))
            word = "".join(ALPHABET[i] for i in rng.integers(0, 26, n)).lower()
            cv.putText(page, word, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2, cv.LINE_AA)
            x += n * 16 + 14
        y += 34
    fake = {"rows": 1, "cols": 1}
    sheet = cv.cvtColor(page, cv.COLOR_GRAY2BGR)
    frame, _ = make_frame({"rows": 1, "cols": 1, "letters": [["A"]], "words": []}, angle=8, tilt=0.1,
                          sheet=(sheet, np.float32([[38, 38], [662, 38], [662, 862], [38, 862]])), seed=seed)
    return frame


def empty_desk(seed: int = 0) -> np.ndarray:
    """طاولة فاضية بدون ورقة."""
    return background(seed=seed)


def make_video(puzzle: dict, n: int = 60, start=None, end=None, still: int = 0, seed: int = 0, font_path=None):
    """فيديو صناعي: الورقة تتحرك من وضع start إلى end خلال n صورة، وقبلها still صورة ثابتة.
    start وend قاموسان فيهما center وscale وangle وtilt.
    الخرج: (frames [BGR, ...], truths [truth, ...]).
    """
    start = start or {"center": (600, 360), "scale": 0.82, "angle": -5, "tilt": 0.05}
    end = end or {"center": (690, 380), "scale": 0.74, "angle": 15, "tilt": 0.15}
    sheet = render_sheet(puzzle, font_path=font_path)
    frames, truths = [], []
    for i in range(still + n):
        t = 0.0 if i < still else (i - still) / max(n - 1, 1)
        pose = {k: (np.array(start[k], float) * (1 - t) + np.array(end[k], float) * t) for k in start}
        frame, truth = make_frame(puzzle, center=tuple(pose["center"]), scale=float(pose["scale"]),
                                  angle=float(pose["angle"]), tilt=float(pose["tilt"]), seed=seed, sheet=sheet)
        frames.append(frame)
        truths.append(truth)
    return frames, truths


def match_corners_error(found, true) -> float:
    """أكبر خطأ (بكسل) بين زوايا موجودة وحقيقية، بغض النظر عن ترتيب البداية (الورقة قد تكون مدوّرة)."""
    found = np.asarray(found, np.float32).reshape(4, 2)
    true = np.asarray(true, np.float32).reshape(4, 2)
    best = np.inf
    for k in range(4):
        rolled = np.roll(true, -k, axis=0)
        best = min(best, float(np.linalg.norm(found - rolled, axis=1).max()))
    return best


def readings_from_letters(letters, confidence: float = 0.95):
    """قراءات مثالية (لاختبار البحث بدون قارئ P3). كل عنصر dict فيه letter وconfidence وtop3."""
    from types import SimpleNamespace
    return [[SimpleNamespace(letter=ch, confidence=confidence, top3=[(ch, confidence), ("?", 0.1), ("?", 0.05)])
             for ch in row] for row in letters]


if __name__ == "__main__":
    os.makedirs("test_output", exist_ok=True)
    p = make_puzzle(12, 12, seed=1)
    f, t = make_frame(p, angle=25, tilt=0.18, scale=0.85)
    for x, y in t["corners"]:
        cv.circle(f, (int(x), int(y)), 8, (0, 0, 255), 3)
    cv.imwrite("test_output/sample_frame.png", f)
    print("letters:")
    for row in p["letters"]:
        print(" ".join(row))
    print("answers:", {w: len(v) for w, v in p["answers"].items()}, "missing:", p["missing"])
    print("saved test_output/sample_frame.png | fonts:", find_fonts())


# -------------------------------------------------------------------------------------
# مشغّل الاختبارات المشترك
# -------------------------------------------------------------------------------------
import importlib
import importlib.util
import sys
import traceback

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RESULTS = []


# أسماء الملفات بالمشروع: ar_wordsearch/<file>.py
MODULES = {"types": "contract", "video": "t1_video", "preprocess": "t1_video", "grid": "t2_grid",
           "letters": "t3_read", "search": "t3_search", "tracking": "t4_track", "overlay": "t5_draw"}
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))    # مجلد project
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.chdir(_ROOT)                    # المسارات (assets/ و test_output/) دايماً من مجلد project


def load(module: str):
    """يستورد ملف الشخص من ar_wordsearch (مثلاً load("grid") -> ar_wordsearch/t2_grid.py)."""
    return importlib.import_module(f"ar_wordsearch.{MODULES[module]}")


def check(ok, message: str) -> bool:
    """يطبع [OK] أو [Not yet] مثل ملفات التقييم. تحت pytest يصير assert."""
    ok = bool(ok)
    print(("[OK]      " if ok else "[Not yet] ") + message)
    RESULTS.append(ok)
    if "pytest" in sys.modules:
        assert ok, message
    return ok


def run(tests) -> None:
    """يشغّل قائمة توابع اختبار ويطبع الملخص."""
    for test in tests:
        print(f"\n--- {test.__name__}")
        try:
            test()
        except NotImplementedError:
            check(False, "not written yet (NotImplementedError)")
        except Exception as error:                                    # noqa: BLE001
            check(False, f"crashed: {type(error).__name__}: {error}")
            traceback.print_exc(limit=2)
    passed = sum(RESULTS)
    print(f"\n========== {passed} / {len(RESULTS)} checks passed ==========")


def timed(fn, *args, repeat: int = 5):
    """الخرج: (نتيجة آخر استدعاء، متوسط الزمن بالـ ms)."""
    start = time.perf_counter()
    for _ in range(repeat):
        out = fn(*args)
    return out, 1000 * (time.perf_counter() - start) / repeat


import time  # noqa: E402
