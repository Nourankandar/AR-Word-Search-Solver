"""
t4_track.py: T4، الحالات والتتبع والتصويت وكشف اليد.
المسؤول: P4

الدخل والخرج لكل تابع مكتوب فوقه. لا تغيّروا الأسماء أو شكل الدخل والخرج بدون موافقة مسؤول الدمج.
التجربة: python -m ar_wordsearch.t4_track   (أو زر Run بـ VSCode)
الاختبار: python tests/test_p4_tracking.py
"""

from __future__ import annotations

if __name__ == "__main__" and not __package__:      # زر Run بـ VSCode: شغّل الملف كجزء من الـ Package (لا تحذفوه)
    import os, runpy, sys
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path[0] = _root
    os.chdir(_root)
    runpy.run_module("ar_wordsearch." + os.path.splitext(os.path.basename(__file__))[0], run_name="__main__", alter_sys=True)
    sys.exit()

import cv2 as cv
import numpy as np

from .contract import CELL, CellReading, Grid, State, WordResult
from .fakes import dep

# من ملفات P2 وP3: الحقيقي إذا انكتب، وإلا البديل الوهمي (فما بتستنى حدا)
detect_grid = dep("t2_grid", "detect_grid")
make_warp = dep("t2_grid", "make_warp")
cell_centers = dep("t2_grid", "cell_centers")
read_grid = dep("t3_read", "read_grid")
choose_orientation = dep("t3_search", "choose_orientation")
search_words = dep("t3_search", "search_words")



def sharpness(gray: np.ndarray) -> float:
    """وضوح الصورة: cv.Laplacian(gray, cv.CV_64F).var().
    الدخل : gray. الخرج : رقم (صغير = مغبّشة، لا تقرأ منها).
    """
    raise NotImplementedError


def is_still(corner_history: list, tol: float = 2.0, n: int = 5) -> bool:
    """هل الورقة ثابتة؟ حركة كل زاوية أقل من tol بكسل لآخر n صور.
    الدخل : corner_history قائمة مصفوفات (4, 2) (آخر واحدة هي الحالية).
    الخرج : True أو False.
    """
    raise NotImplementedError


class LetterVoter:
    """تصويت على حرف كل خلية عبر 5 إلى 10 صور، مع وزن للثقة."""

    def __init__(self, rows: int, cols: int, needed: int = 5):
        """الدخل : rows، cols، needed عدد الصور المطلوبة. الخرج : لا شيء."""
        raise NotImplementedError

    def add(self, readings: list) -> None:
        """الدخل : readings من read_grid لصورة واحدة. الخرج : لا شيء."""
        raise NotImplementedError

    def ready(self) -> bool:
        """الخرج : True إذا تجمّع needed صورة."""
        raise NotImplementedError

    def result(self) -> list:
        """الخرج : readings نهائية rows x cols من CellReading (الحرف الفائز، والثقة = نسبة الأصوات الموزونة)."""
        raise NotImplementedError


class Tracker:
    """تتبع الورقة بـ Lucas-Kanade + findHomography + RANSAC."""

    def start(self, gray: np.ndarray, corners: np.ndarray) -> None:
        """بدء التتبع: Mask لمنطقة الشبكة ثم goodFeaturesToTrack.
        الدخل : gray الصورة الرمادية الأصلية، corners (4, 2) الحالية.
        الخرج : لا شيء (يحفظ النقاط والصورة والزوايا).
        """
        raise NotImplementedError

    def update(self, gray: np.ndarray) -> tuple:
        """calcOpticalFlowPyrLK للأمام وللخلف (حذف النقاط التي لا ترجع لمكانها)، ثم findHomography بـ RANSAC،
        ثم perspectiveTransform للزوايا، والتأكد أن الشكل محدب ومساحته منطقية.
        الدخل : gray الصورة الجديدة.
        الخرج : (ok, corners, info): ok = False إذا النقاط < 30 أو الخطأ > 3 بكسل أو أغلبها شاذة.
                corners (4, 2) الجديدة. info = {'points': int, 'inliers': float, 'error': float}.
        """
        raise NotImplementedError


class OcclusionDetector:
    """كشف اليد وتبديل الورقة بمقارنة الخلايا بصورة مرجعية."""

    def set_reference(self, warped_gray: np.ndarray, rows: int, cols: int) -> None:
        """الدخل : warped_gray الشبكة المستقيمة وقت القراءة، rows، cols. الخرج : لا شيء."""
        raise NotImplementedError

    def update(self, warped_gray: np.ndarray) -> tuple:
        """مقارنة كل خلية بالمرجعية، مع انتظار 2 إلى 3 صور قبل القرار (ضد الرمش).
        الدخل : warped_gray الحالية.
        الخرج : (occluded, paper_changed): occluded مصفوفة bool (rows, cols) للخلايا المغطاة،
                paper_changed = True إذا أغلب الخلايا تغيّرت لعدة صور (الورقة تبدّلت).
        """
        raise NotImplementedError


class StateMachine:
    """ينظم الحالات الخمس ويقرر متى نكشف ونقرأ ونتتبع."""

    def __init__(self, templates: dict, words: list):
        """الدخل : templates، words. الخرج : لا شيء. الحالة الأولى SEARCH."""
        raise NotImplementedError

    def step(self, frame: np.ndarray) -> dict:
        """Frame واحدة: SEARCH (detect_grid) ثم LOCK (is_still) ثم READ (LetterVoter، وتجاهل المغبّشة)
        ثم choose_orientation وsearch_words ثم TRACK (Tracker.update وOcclusionDetector) ثم LOST.
        لا يعيد البحث إلا إذا تغيّرت مصفوفة الحروف.
        الدخل : frame BGR.
        الخرج : {'state': State, 'grid': Grid أو None, 'results': [WordResult], 'occluded': (rows, cols) bool أو None,
                 'full_detection': bool (هل عملنا كشف كامل بهذه الصورة)}.
        """
        raise NotImplementedError

    def reset(self) -> None:
        """مسح كل شي والرجوع لـ SEARCH. الدخل والخرج: لا شيء."""
        raise NotImplementedError

    def detection_ratio(self) -> float:
        """الخرج : نسبة الصور التي عملنا فيها كشف كامل (لازم <= 0.20 بمشهد ثابت)."""
        raise NotImplementedError


# =====================================================================================
# التجربة: python -m ar_wordsearch.t4_track  (أو زر Run بـ VSCode)
# بتشغّل StateMachine على assets/sample_video.mp4 وبتعرض الحالة والزوايا. q للخروج.
# T2 وT3 حقيقيين إذا انكتبوا، وإلا وهميين (فما بتستنى حدا).
# =====================================================================================
def _demo():
    from .fakes import asset, USED
    words = dep("t3_search", "load_words")("words.txt")
    templates = dep("t3_read", "load_templates")("assets/templates")
    machine = StateMachine(templates, words)
    video = cv.VideoCapture(asset("sample_video.mp4"))
    states = []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        out = machine.step(frame)
        states.append(out["state"].value)
        view = frame.copy()
        if out["grid"] is not None:
            cv.polylines(view, [np.int32(out["grid"].corners)], True, (0, 0, 255), 2)
        if out.get("occluded") is not None:
            for r, c in zip(*np.nonzero(out["occluded"])):
                x, y = out["grid"].centers[r, c]
                cv.circle(view, (int(x), int(y)), 8, (255, 0, 255), -1)
        cv.putText(view, f"{out['state'].value}  full detection: {out['full_detection']}", (10, 40), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv.imshow("T4", view)
        if cv.waitKey(30) & 0xFF in (ord("q"), 27):
            break
    cv.destroyAllWindows()
    print("states:", " ".join(s[0] for s in states))
    print(f"full detection in {100 * machine.detection_ratio():.0f}% of the frames (want <= 20%)")
    print("fake parts used:", sorted(USED) or "none")


if __name__ == "__main__":
    from .fakes import run_demo
    run_demo(_demo)
