"""
t2_grid.py: T2، إيجاد الشبكة والزوايا والـ Warp وعدّ الصفوف والأعمدة.
المسؤول: P2

الدخل والخرج لكل تابع مكتوب فوقه. لا تغيّروا الأسماء أو شكل الدخل والخرج بدون موافقة مسؤول الدمج.
التجربة: python -m ar_wordsearch.t2_grid   (أو زر Run بـ VSCode)
الاختبار: python tests/test_p2_grid.py
"""

from __future__ import annotations

if __name__ == "__main__" and not __package__:      # زر Run بـ VSCode: شغّل الملف كجزء من الـ Package (لا تحذفوه)
    import os, runpy, sys
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path[0] = _root
    os.chdir(_root)
    runpy.run_module("ar_wordsearch." + os.path.splitext(os.path.basename(__file__))[0], run_name="__main__", alter_sys=True)
    sys.exit()

from typing import Optional

import cv2 as cv
import numpy as np

from .contract import CELL, Grid
from .fakes import dep

# من ملف P1: الحقيقي إذا انكتب، وإلا البديل الوهمي (فما بتستنى P1)
downscale = dep("t1_video", "downscale")
to_binary = dep("t1_video", "to_binary")



def find_candidates(binary: np.ndarray, min_area: float = 2000) -> list:
    """findContours بـ RETR_TREE (حتى يطلع الحد الداخلي للإطار)، ثم approxPolyDP بـ 2% من المحيط،
    ونخلي الرباعي المحدب فقط (isContourConvex). نرتب حسب المساحة ونخلي أكبر 3 إلى 5.
    الدخل : binary من to_binary، min_area أصغر مساحة.
    الخرج : قائمة رباعيات، كل واحد (4, 2) float32 بإحداثيات الصورة المصغّرة.
    """
    contours, _ = cv.findContours(binary, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    quads = []
    for contour in contours:
        if cv.contourArea(contour) < min_area:
            continue
        approx = cv.approxPolyDP(contour, 0.02 * cv.arcLength(contour, True), True)
        if len(approx) == 4 and cv.isContourConvex(approx):
            quads.append(approx.reshape(4, 2).astype(np.float32))
    quads.sort(key=cv.contourArea, reverse=True)
    return quads[:5]


def find_text_block(binary: np.ndarray, min_letters: int = 20) -> list:
    """شبكة بدون إطار: نلاقي كتلة الحروف نفسها بدل الإطار.
    1) بقع بحجم حرف (أغلبية البقع بالصفحة هي حروف الشبكة).
    2) نجمعها بسطور حسب y، ونخلي السطور المنتظمة فقط (حروف الشبكة مسافاتها متساوية،
       بينما العنوان وقائمة الكلمات مسافاتها مختلفة بسبب الفراغ بين الكلمات).
    3) أصغر مستطيل حول الحروف المنتظمة، منوسّعه نص خلية من كل جهة.
    الدخل : binary من to_binary (المصغّرة). الخرج : قائمة فيها رباعي واحد (4, 2) float32، أو قائمة فاضية.
    """
    count, _, stats, cents = cv.connectedComponentsWithStats(binary, connectivity=8)
    boxes = [(stats[i], cents[i]) for i in range(1, count)
             if stats[i, cv.CC_STAT_AREA] >= 12 and stats[i, cv.CC_STAT_HEIGHT] >= 6]
    if len(boxes) < min_letters:
        return []
    height = float(np.median([st[cv.CC_STAT_HEIGHT] for st, _ in boxes]))
    keep = [ce for st, ce in boxes
            if abs(st[cv.CC_STAT_HEIGHT] - height) <= 0.35 * height and st[cv.CC_STAT_WIDTH] <= 1.6 * height]
    if len(keep) < min_letters:
        return []

    keep.sort(key=lambda p: p[1])                                    # نرتب حسب y ونقسم لسطور
    lines, current = [], [keep[0]]
    for point in keep[1:]:
        if point[1] - np.mean([q[1] for q in current]) > 0.6 * height:
            lines.append(current)
            current = []
        current.append(point)
    lines.append(current)

    good = []
    for line in lines:
        line = sorted(line, key=lambda q: q[0])
        if len(line) < 6:
            continue
        xs = np.array([q[0] for q in line])
        step = np.median(np.diff(xs))
        chains, chain = [], [line[0]]                                    # نقطع السطر عند أي فجوة مو من مضاعفات الخطوة (ضجيج)
        for prev, point in zip(line, line[1:]):
            gap = point[0] - prev[0]
            k = max(round(gap / step), 1)
            if k <= 2 and abs(gap - k * step) < 0.25 * step:
                chain.append(point)
            else:
                chains.append(chain)
                chain = [point]
        chains.append(chain)
        best = max(chains, key=len)                                      # أطول سلسلة منتظمة بالسطر
        if len(best) >= 6:
            good.append(best)
    if good:                                                             # نشيل السطور الأقصر بوضوح (حروف ضايعة أو ضجيج)
        longest = np.percentile([len(line) for line in good], 75)
        good = [line for line in good if len(line) >= 0.9 * longest]
    if len(good) < 6 or sum(len(line) for line in good) < min_letters:
        return []
    inside = np.float32([q for line in good for q in line])
    pitch = float(np.median([np.median(np.diff([q[0] for q in line])) for line in good]))
    (cx, cy), (w, h), angle = cv.minAreaRect(inside)
    box = cv.boxPoints(((cx, cy), (w + pitch, h + pitch), angle))
    return [box.astype(np.float32)]


def order_corners(quad: np.ndarray) -> np.ndarray:
    """ترتيب ثابت: أعلى يسار (أصغر x+y) ثم مع عقارب الساعة حول المركز.
    الدخل : quad (4, 2).
    الخرج : (4, 2) float32 بالترتيب: أعلى يسار، أعلى يمين، أسفل يمين، أسفل يسار.
    """
    pts = np.float32(quad).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    start =np.argmin(pts.sum(axis=1))
    return np.roll(pts, -int(start), axis=0)


def grid_score(gray: np.ndarray, quad: np.ndarray) -> float:
    """هل هذا الرباعي شبكة حروف؟ Warp سريع لـ 400x400، عتبة، عدّ البقع بحجم حرف، وانتظامها بصفوف وأعمدة.
    الدخل : gray الصورة الرمادية المصغّرة، quad (4, 2) مرتب.
    الخرج : علامة 0.0 إلى 1.0 (صفحة نص أو حافة ورقة = علامة منخفضة).
    """
    dst = np.float32([[0, 0], [400, 0], [400, 400], [0, 400]])
    warped = cv.warpPerspective(gray, cv.getPerspectiveTransform(np.float32(quad), dst), (400, 400))
    _, binary = cv.threshold(warped, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    binary = _crop(_strip_lines(binary))
    good = sum(_count_peaks(binary.sum(axis=a)) is not None for a in (1, 0))
    return {2: 1.0, 1: 0.3, 0: 0.0}[good]


def choose_grid(gray: np.ndarray, candidates: list, min_score: float = 0.5) -> Optional[np.ndarray]:
    """اختيار المرشح الأكثر انتظاماً (مش الأكبر مساحة).
    الدخل : gray المصغّرة، candidates من find_candidates.
    الخرج : (4, 2) زوايا الشبكة بإحداثيات المصغّرة، أو None (لا توجد شبكة).
    """
    scored = []
    for quad in candidates:
        quad = order_corners(quad)
        score = grid_score(gray, quad)
        if score >= min_score:
            scored.append((-score, cv.contourArea(quad), len(scored), quad))
    return min(scored)[3] if scored else None


def refine_corners(gray_full: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """تحسين الزوايا بدقة Sub-pixel بـ cornerSubPix.
    الدخل : gray_full رمادي بالحجم الأصلي، corners (4, 2) بإحداثيات الأصلية (بعد الضرب بـ scale).
    الخرج : (4, 2) float32 محسّنة.
    """
    pts = np.float32(corners).reshape(-1, 1, 2).copy()
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv.cornerSubPix(gray_full, pts, (5, 5), (-1, -1), criteria)
    return pts.reshape(4, 2)

def _strip_lines(binary: np.ndarray) -> np.ndarray:
    """نمسح الخطوط الطويلة (إطار الشبكة وخطوط الجدول بين الخانات) حتى تبقى الحروف فقط.
    الخط بيمتد على ثلث عرض الشبكة على الأقل، والحرف عمره ما بيوصل لهالطول.
    الدخل : binary أبيض وأسود (الحبر أبيض). الخرج : نسخة بدون الخطوط الطويلة.
    """
    h, w = binary.shape
    horizontal = cv.morphologyEx(binary, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_RECT, (max(w // 3, 3), 1)))
    vertical = cv.morphologyEx(binary, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_RECT, (1, max(h // 3, 3))))
    lines = cv.dilate(cv.bitwise_or(horizontal, vertical), np.ones((3, 3), np.uint8))
    return cv.bitwise_and(binary, cv.bitwise_not(lines))


def _crop(binary: np.ndarray) -> np.ndarray:
    """قص هامش صغير (2%) لتروح بقايا الإطار."""
    m = binary.shape[0] // 50
    return binary[m:-m, m:-m]


def _count_peaks(profile: np.ndarray) -> Optional[int]:
    """عدّ التلال بمجموع الحبر. الخرج: العدد (8 لـ 16) بمسافات منتظمة، وإلا None."""
    ink = profile >0.08 * profile.max()
    edges = np.flatnonzero(np.diff(np.r_[0, ink.astype(np.int8), 0]))
    starts, ends = edges[::2], edges[1::2]
    centers = [(s + e) / 2 for s, e in zip(starts, ends) if e - s >= 3]
    if not 6<= len(centers) <= 20:
        return None
    gaps = np.diff(centers)
    return len(centers) if gaps.std() < 0.2 * gaps.mean() else None

def count_rows_cols(warped_binary: np.ndarray) -> tuple:
    """عدّ الصفوف والأعمدة من Projection Profile (مجموع الحبر لكل سطر ولكل عمود، وعدّ التلال).
    الدخل : warped_binary الشبكة المستقيمة (800x800) أبيض وأسود، بعد قص هامش صغير.
    الخرج : (rows, cols) بين 8 و16، أو None إذا العدد غير منطقي أو المسافات غير منتظمة.
    """
    binary = _crop(_strip_lines(warped_binary))
    rows = _count_peaks(binary.sum(axis=1))
    cols = _count_peaks(binary.sum(axis=0))
    return (rows, cols) if rows and cols else None


def make_warp(frame: np.ndarray, corners: np.ndarray, rows: int, cols: int) -> tuple:
    """Warp نهائي بخلايا مربعة.
    الدخل : frame BGR الأصلية، corners (4, 2)، rows، cols.
    الخرج : (warped, H, H_inv): warped (rows * CELL, cols * CELL, 3)، H وH_inv (3, 3).
    """
    width, height = cols * CELL, rows * CELL
    dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    H = cv.getPerspectiveTransform(np.float32(corners), dst)
    return cv.warpPerspective(frame, H, (width, height), flags=cv.INTER_CUBIC), H, np.linalg.inv(H)


def cell_centers(rows: int, cols: int, H_inv: np.ndarray) -> np.ndarray:
    """مركز كل خلية بالصورة الأصلية بـ perspectiveTransform.
    الدخل : rows، cols، H_inv.
    الخرج : (rows, cols, 2) float32.
    """
    points = np.float32([[(c + 0.5) * CELL, (r + 0.5) * CELL] for r in range(rows) for c in range(cols)])
    points = cv.perspectiveTransform(points.reshape(-1, 1, 2), H_inv)
    return points.reshape(rows, cols, 2)


def neighbors(r: int, c: int, rows: int, cols: int) -> list:
    """الجيران الثمانية داخل الشبكة فقط (انتبه للأطراف).
    الدخل : (r, c) الخلية، rows، cols.
    الخرج : قائمة [(r2, c2), ...] من 3 إلى 8 خلايا.
    """
    return [(r + dr, c + dc)
        for dr in (-1, 0, 1) for dc in (-1, 0, 1)
        if (dr, dc) != (0, 0) and 0 <= r + dr < rows and 0 <= c + dc < cols]


def rotate_grid(grid: Grid, k: int, frame: np.ndarray) -> Grid:
    """تدوير ترتيب الزوايا k مرة (90 درجة) وإعادة الـ Warp. يستعمله اختيار الاتجاه.
    الدخل : grid، k = 0, 1, 2, 3، frame الأصلية.
    الخرج : Grid جديدة (rows وcols تتبادل إذا k فردي).
    """
    corners = np.roll(np.float32(grid.corners), -k, axis=0)
    rows, cols = (grid.cols, grid.rows) if k % 2 else (grid.rows, grid.cols)
    warped, H, H_inv = make_warp(frame, corners, rows, cols)
    return Grid(corners, H, H_inv, rows, cols, warped, cell_centers(rows, cols, H_inv))


def detect_grid(frame: np.ndarray) -> Optional[Grid]:
    """التابع الرئيسي لـ T2: downscale ثم to_binary ثم find_candidates ثم choose_grid ثم refine_corners
    ثم Warp أولي 800x800 ثم count_rows_cols ثم make_warp ثم cell_centers.
    الدخل : frame BGR بالحجم الأصلي.
    الخرج : Grid أو None (لا توجد شبكة: صفحة نص، طاولة فاضية).
    """
    small, scale = downscale(frame)
    gray, binary = to_binary(small)
    quad = choose_grid(gray, find_candidates(binary))
    framed = quad is not None
    if quad is None:                                  # ما في إطار: ندوّر على كتلة الحروف نفسها
        quad = choose_grid(gray, find_text_block(binary))
    if quad is None:
        return None
    gray_full = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    h, w = gray_full.shape
    rough = np.float32(quad * scale)
    rough[:, 0] = rough[:, 0].clip(0, w - 1)          # الزاوية لازم تبقى جوّا الصورة
    rough[:, 1] = rough[:, 1].clip(0, h - 1)
    corners = rough.copy()
    if framed:                                        # بدون إطار ما في زاوية حقيقية نثبّتها
        try:
            corners = refine_corners(gray_full, rough)
        except cv.error:
            corners = rough.copy()

    dst = np.float32([[0, 0], [800, 0], [800, 800], [0, 800]])
    flat = cv.warpPerspective(gray_full, cv.getPerspectiveTransform(rough, dst), (800, 800))
    _, flat = cv.threshold(flat, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    size = count_rows_cols(flat)
    if size is None:
        return None
    rows, cols = size
    warped, H, H_inv = make_warp(frame, corners, rows, cols)
    return Grid(corners, H, H_inv, rows, cols, warped, cell_centers(rows, cols, H_inv))


# =====================================================================================
# التجربة: python -m ar_wordsearch.t2_grid  (أو زر Run بـ VSCode)
# بتكشف الشبكة بـ assets/sample_frame.png: الأحمر زواياك، والأخضر الزوايا الصحيحة، والنقاط مراكز الخلايا.
# =====================================================================================
def _demo():
    import json
    from .fakes import asset, show
    frame = cv.imread(asset("sample_frame.png"))
    with open(asset("sample_truth.json")) as f:
        truth = np.float32(json.load(f)["sample_frame"])
    grid = detect_grid(frame)
    view = frame.copy()
    cv.polylines(view, [np.int32(truth)], True, (0, 200, 0), 2)
    if grid is None:
        print("detect_grid returned None (no grid found)")
    else:
        error = min(np.linalg.norm(np.roll(grid.corners, -k, axis=0) - truth, axis=1).max() for k in range(4))
        print(f"grid {grid.rows} x {grid.cols} (want 12 x 12), corner error {error:.1f} px (want < 6)")
        cv.polylines(view, [np.int32(grid.corners)], True, (0, 0, 255), 2)
        for x, y in grid.centers.reshape(-1, 2):
            cv.circle(view, (int(x), int(y)), 3, (255, 0, 0), -1)
        show("T2: warped grid", grid.warped)
    show("T2: red = yours, green = true", view)


if __name__ == "__main__":
    from .fakes import run_demo
    run_demo(_demo)