"""
t5_draw.py: T5، طبقة الخطوط والإسقاط وشريط الحالة.
المسؤول: P5

الدخل والخرج لكل تابع مكتوب فوقه. لا تغيّروا الأسماء أو شكل الدخل والخرج بدون موافقة مسؤول الدمج.
التجربة: python -m ar_wordsearch.t5_draw   (أو زر Run بـ VSCode)
الاختبار: python tests/test_p5_overlay.py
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

from .contract import CELL, Grid, State



def word_colors(n: int) -> list:
    """الدخل : n عدد الكلمات. الخرج : n لون BGR مختلفة واضحة [(b, g, r), ...]."""
    raise NotImplementedError


def draw_lines(results: list, rows: int, cols: int, colors: list, occluded: Optional[np.ndarray] = None) -> tuple:
    """لوحة بحجم الشبكة المستقيمة: لكل كلمة موجودة cv.line سميك (حوالي 60% من الخلية) من مركز أول خلية لمركز آخر خلية
    (النهايات تطلع مدوّرة). الكلمة uncertain تتميّز (مثلاً خط أرفع أو متقطع). الخلايا المغطاة تُمسح من الـ Mask.
    الدخل : results، rows، cols، colors، occluded (rows, cols) bool أو None.
    الخرج : (canvas, mask): canvas (rows * CELL, cols * CELL, 3) uint8، mask (rows * CELL, cols * CELL) uint8.
    """
    raise NotImplementedError


class PoseSmoother:
    """تنعيم الزوايا عبر الزمن ضد الاهتزاز."""

    def smooth(self, corners: np.ndarray, alpha: float = 0.6, jump: float = 15.0) -> np.ndarray:
        """مزيج من الجديدة والقديمة. إذا الحركة أكبر من jump بكسل نأخذ الجديدة مباشرة (بدون تأخير).
        الدخل : corners (4, 2) الحالية.
        الخرج : (4, 2) منعّمة.
        """
        raise NotImplementedError

    def reset(self) -> None:
        """مسح الحالة. الدخل والخرج: لا شيء."""
        raise NotImplementedError


def project_overlay(frame: np.ndarray, canvas: np.ndarray, mask: np.ndarray, H_inv: np.ndarray,
                    alpha: float = 0.45) -> np.ndarray:
    """إسقاط اللوحة والـ Mask على الصورة بـ warpPerspective(H_inv) ثم دمج بشفافية alpha بمكان الخطوط فقط.
    الدخل : frame BGR، canvas وmask من draw_lines، H_inv من الزوايا المنعّمة، alpha.
    الخرج : صورة BGR جديدة بحجم frame.
    """
    raise NotImplementedError


def draw_status_bar(frame: np.ndarray, results: list, colors: list, state: State, fps: float) -> np.ndarray:
    """شريط أسفل الصورة: الكلمات الموجودة بألوان خطوطها، وغير الموجودة بلون رمادي، والحالة، وFPS.
    الدخل : frame، results، colors، state، fps.
    الخرج : صورة BGR بنفس الحجم.
    """
    raise NotImplementedError


def draw_debug(frame: np.ndarray, grid: Optional[Grid], readings: Optional[list]) -> np.ndarray:
    """وضع Debug: الزوايا والمربعات المرشحة ونقاط التتبع والحروف المقروءة فوق كل خلية.
    الدخل : frame، grid، readings.
    الخرج : صورة BGR.
    """
    raise NotImplementedError


def reprojection_error(drawn_corners: np.ndarray, true_corners: np.ndarray) -> float:
    """دقة الإسقاط: متوسط المسافة بين الزوايا المرسومة والحقيقية.
    الدخل : مصفوفتان (4, 2). الخرج : بكسل (float).
    """
    raise NotImplementedError


# =====================================================================================
# التجربة: python -m ar_wordsearch.t5_draw  (أو زر Run بـ VSCode)
# بترسم نتائج ورقة المثال على assets/sample_frame.png (الشبكة والنتائج وهمية صحيحة، فما بتستنى حدا).
# الصورة التانية: خلية مغطاة باليد بالنص (لازم ما ينرسم فوقها).
# =====================================================================================
def _demo():
    from .fakes import asset, show, detect_grid as fake_grid, read_grid as fake_read, search_words as fake_search
    frame = cv.imread(asset("sample_frame.png"))
    grid = fake_grid(frame)
    words = ["PIXEL", "CAMERA", "VISION", "CORNER", "MATRIX", "FILTER", "LEVEL", "ZEBRA"]
    results = fake_search(fake_read(grid), words)
    results[1].uncertain = True
    colors = word_colors(len(results))
    canvas, mask = draw_lines(results, grid.rows, grid.cols, colors)
    out = project_overlay(frame, canvas, mask, grid.H_inv)
    out = draw_status_bar(out, results, colors, State.TRACK, 30.0)
    show("T5: lines on the paper (CAMERA is uncertain)", out)
    occluded = np.zeros((grid.rows, grid.cols), bool)
    occluded[3:7, 4:8] = True
    canvas, mask = draw_lines(results, grid.rows, grid.cols, colors, occluded)
    show("T5: covered cells (rows 3-6, cols 4-7) have no line", project_overlay(frame, canvas, mask, grid.H_inv))


if __name__ == "__main__":
    from .fakes import run_demo
    run_demo(_demo)
