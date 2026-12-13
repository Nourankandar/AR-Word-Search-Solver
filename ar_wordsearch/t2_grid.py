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
    raise NotImplementedError


def order_corners(quad: np.ndarray) -> np.ndarray:
    """ترتيب ثابت: أعلى يسار (أصغر x+y) ثم مع عقارب الساعة حول المركز.
    الدخل : quad (4, 2).
    الخرج : (4, 2) float32 بالترتيب: أعلى يسار، أعلى يمين، أسفل يمين، أسفل يسار.
    """
    raise NotImplementedError


def grid_score(gray: np.ndarray, quad: np.ndarray) -> float:
    """هل هذا الرباعي شبكة حروف؟ Warp سريع لـ 400x400، عتبة، عدّ البقع بحجم حرف، وانتظامها بصفوف وأعمدة.
    الدخل : gray الصورة الرمادية المصغّرة، quad (4, 2) مرتب.
    الخرج : علامة 0.0 إلى 1.0 (صفحة نص أو حافة ورقة = علامة منخفضة).
    """
    raise NotImplementedError


def choose_grid(gray: np.ndarray, candidates: list, min_score: float = 0.5) -> Optional[np.ndarray]:
    """اختيار المرشح الأكثر انتظاماً (مش الأكبر مساحة).
    الدخل : gray المصغّرة، candidates من find_candidates.
    الخرج : (4, 2) زوايا الشبكة بإحداثيات المصغّرة، أو None (لا توجد شبكة).
    """
    raise NotImplementedError


def refine_corners(gray_full: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """تحسين الزوايا بدقة Sub-pixel بـ cornerSubPix.
    الدخل : gray_full رمادي بالحجم الأصلي، corners (4, 2) بإحداثيات الأصلية (بعد الضرب بـ scale).
    الخرج : (4, 2) float32 محسّنة.
    """
    raise NotImplementedError


def count_rows_cols(warped_binary: np.ndarray) -> tuple:
    """عدّ الصفوف والأعمدة من Projection Profile (مجموع الحبر لكل سطر ولكل عمود، وعدّ التلال).
    الدخل : warped_binary الشبكة المستقيمة (800x800) أبيض وأسود، بعد قص هامش صغير.
    الخرج : (rows, cols) بين 8 و16، أو None إذا العدد غير منطقي أو المسافات غير منتظمة.
    """
    raise NotImplementedError


def make_warp(frame: np.ndarray, corners: np.ndarray, rows: int, cols: int) -> tuple:
    """Warp نهائي بخلايا مربعة.
    الدخل : frame BGR الأصلية، corners (4, 2)، rows، cols.
    الخرج : (warped, H, H_inv): warped (rows * CELL, cols * CELL, 3)، H وH_inv (3, 3).
    """
    raise NotImplementedError


def cell_centers(rows: int, cols: int, H_inv: np.ndarray) -> np.ndarray:
    """مركز كل خلية بالصورة الأصلية بـ perspectiveTransform.
    الدخل : rows، cols، H_inv.
    الخرج : (rows, cols, 2) float32.
    """
    raise NotImplementedError


def neighbors(r: int, c: int, rows: int, cols: int) -> list:
    """الجيران الثمانية داخل الشبكة فقط (انتبه للأطراف).
    الدخل : (r, c) الخلية، rows، cols.
    الخرج : قائمة [(r2, c2), ...] من 3 إلى 8 خلايا.
    """
    raise NotImplementedError


def rotate_grid(grid: Grid, k: int, frame: np.ndarray) -> Grid:
    """تدوير ترتيب الزوايا k مرة (90 درجة) وإعادة الـ Warp. يستعمله اختيار الاتجاه.
    الدخل : grid، k = 0, 1, 2, 3، frame الأصلية.
    الخرج : Grid جديدة (rows وcols تتبادل إذا k فردي).
    """
    raise NotImplementedError


def detect_grid(frame: np.ndarray) -> Optional[Grid]:
    """التابع الرئيسي لـ T2: downscale ثم to_binary ثم find_candidates ثم choose_grid ثم refine_corners
    ثم Warp أولي 800x800 ثم count_rows_cols ثم make_warp ثم cell_centers.
    الدخل : frame BGR بالحجم الأصلي.
    الخرج : Grid أو None (لا توجد شبكة: صفحة نص، طاولة فاضية).
    """
    raise NotImplementedError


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
