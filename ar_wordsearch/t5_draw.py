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
    # 12 لون جاهزين، مختارين يكونوا بعاد عن بعض وواضحين فوق ورقة بيضا. (الترتيب BGR مو RGB!)
    base = [
        (0, 0, 230),      # أحمر
        (0, 180, 0),      # أخضر
        (230, 80, 0),     # أزرق
        (0, 200, 255),    # أصفر برتقالي
        (200, 0, 200),    # بنفسجي فاتح (ماجنتا)
        (200, 200, 0),    # سماوي
        (0, 110, 255),    # برتقالي
        (150, 0, 90),     # بنفسجي غامق
        (120, 255, 120),  # أخضر فاتح
        (0, 0, 120),      # خمري
        (255, 150, 150),  # أزرق فاتح
        (40, 90, 140),    # بني
    ]
    colors = []
    for i in range(n):
        if i < len(base):
            colors.append(base[i])
        else:
            # إذا الكلمات أكتر من 12: منولّد ألوان من دائرة الألوان (HSV) بزوايا متباعدة
            hue = int((i * 37) % 180)                      # 37 رقم بيوزّع الألوان منيح على الدائرة
            hsv = np.uint8([[[hue, 255, 230]]])
            b, g, r = cv.cvtColor(hsv, cv.COLOR_HSV2BGR)[0, 0]
            colors.append((int(b), int(g), int(r)))
    return colors


def _cell_center(r: int, c: int) -> tuple:
    """مركز الخلية (r, c) بالشبكة المستقيمة، كنقطة (x, y) بالبكسل. (x = العمود، y = الصف)"""
    return int((c + 0.5) * CELL), int((r + 0.5) * CELL)


def draw_lines(results: list, rows: int, cols: int, colors: list, occluded: Optional[np.ndarray] = None) -> tuple:
    """لوحة بحجم الشبكة المستقيمة: لكل كلمة موجودة cv.line سميك (حوالي 60% من الخلية) من مركز أول خلية لمركز آخر خلية
    (النهايات تطلع مدوّرة). الكلمة uncertain تتميّز (مثلاً خط أرفع أو متقطع). الخلايا المغطاة تُمسح من الـ Mask.
    الدخل : results، rows، cols، colors، occluded (rows, cols) bool أو None.
    الخرج : (canvas, mask): canvas (rows * CELL, cols * CELL, 3) uint8، mask (rows * CELL, cols * CELL) uint8.
    """
    h, w = rows * CELL, cols * CELL
    canvas = np.zeros((h, w, 3), np.uint8)          # اللوحة: صورة ملونة سودا فاضية بحجم الشبكة المستقيمة
    mask = np.zeros((h, w), np.uint8)               # القناع: أسود = ما في رسم، أبيض (255) = في خط

    thick = int(0.6 * CELL)                         # خط الكلمة الأكيدة: 60% من الخلية (38 بكسل)
    thin = int(0.3 * CELL)                          # خط الكلمة مع شك: أرفع (19 بكسل)

    for res, color in zip(results, colors):
        if not res.found or not res.cells:          # الكلمة مو موجودة: ما منرسم شي
            continue
        width = thin if res.uncertain else thick
        places = [res.cells] + list(res.other_matches)   # المكان الأساسي + أي مكان تاني إذا الكلمة مكررة
        for cells in places:
            p0 = _cell_center(*cells[0])            # مركز أول حرف
            p1 = _cell_center(*cells[-1])           # مركز آخر حرف
            # نفس الخط بنفس السماكة عاللوحة (باللون) وعالقناع (بالأبيض)
            cv.line(canvas, p0, p1, color, width, cv.LINE_AA)
            cv.line(mask, p0, p1, 255, width, cv.LINE_AA)
            if res.uncertain:
                # علامة الشك: دائرة مفرّغة حوالين أول حرف
                cv.circle(canvas, p0, int(0.42 * CELL), color, 4, cv.LINE_AA)
                cv.circle(mask, p0, int(0.42 * CELL), 255, 4, cv.LINE_AA)

    if occluded is not None:
        # الخلايا المغطاية بالإيد: منمسح منها الرسم (من القناع ومن اللوحة)
        for r in range(rows):
            for c in range(cols):
                if occluded[r, c]:
                    y0, x0 = r * CELL, c * CELL
                    mask[y0:y0 + CELL, x0:x0 + CELL] = 0
                    canvas[y0:y0 + CELL, x0:x0 + CELL] = 0
    return canvas, mask


class PoseSmoother:
    """تنعيم الزوايا عبر الزمن ضد الاهتزاز."""

    def __init__(self) -> None:
        self.prev = None                            # الزوايا المنعّمة من الصورة يلي قبل (لسا ما في)

    def smooth(self, corners: np.ndarray, alpha: float = 0.6, jump: float = 15.0) -> np.ndarray:
        """مزيج من الجديدة والقديمة. إذا الحركة أكبر من jump بكسل نأخذ الجديدة مباشرة (بدون تأخير).
        الدخل : corners (4, 2) الحالية.
        الخرج : (4, 2) منعّمة.
        """
        corners = np.float32(corners)
        prev = self.prev                            # الزوايا المنعّمة من الصورة يلي قبل (أو None بأول مرة)

        if prev is None:                            # أول صورة: ما في شي قديم نمزج معه
            self.prev = corners.copy()
            return self.prev.copy()

        move = float(np.abs(corners - prev).max())  # أكبر حركة لأي زاوية (بالبكسل)
        if move > jump:
            self.prev = corners.copy()              # حركة كبيرة: خود الجديدة دغري لحتى الخط ما يتأخر
        else:
            self.prev = alpha * corners + (1 - alpha) * prev   # رجفة صغيرة: مزيج (60% جديد + 40% قديم)
        return self.prev.copy()

    def reset(self) -> None:
        """مسح الحالة. الدخل والخرج: لا شيء."""
        self.prev = None                            # انسى الزوايا القديمة: الصورة الجاية بتنعامل كأنها الأولى


def project_overlay(frame: np.ndarray, canvas: np.ndarray, mask: np.ndarray, H_inv: np.ndarray,
                    alpha: float = 0.45) -> np.ndarray:
    """إسقاط اللوحة والـ Mask على الصورة بـ warpPerspective(H_inv) ثم دمج بشفافية alpha بمكان الخطوط فقط.
    الدخل : frame BGR، canvas وmask من draw_lines، H_inv من الزوايا المنعّمة، alpha.
    الخرج : صورة BGR جديدة بحجم frame.
    """
    h, w = frame.shape[:2]
    # 1) رجّع اللوحة والقناع من الشبكة المستقيمة لمكان الورقة المايلة بالصورة
    canvas_on_frame = cv.warpPerspective(canvas, H_inv, (w, h))
    mask_on_frame = cv.warpPerspective(mask, H_inv, (w, h))

    out = frame.copy()                              # ما منغيّر الصورة الأصلية
    where = mask_on_frame > 127                     # البكسلات يلي فيها خط
    if not where.any():
        return out

    # 2) منشتغل بس جوّا المستطيل يلي فيه الخطوط (أسرع بكتير من الصورة كلها)
    ys, xs = np.nonzero(where)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    roi_frame = frame[y0:y1, x0:x1]
    roi_canvas = canvas_on_frame[y0:y1, x0:x1]
    roi_where = where[y0:y1, x0:x1]

    # 3) مزج بشفافية: 55% من الصورة + 45% من لون الخط
    blended = cv.addWeighted(roi_frame, 1 - alpha, roi_canvas, alpha, 0)

    # 4) حط المزج بس بمكان الخطوط، والباقي بيضل متل ما هو
    roi_out = out[y0:y1, x0:x1]
    roi_out[roi_where] = blended[roi_where]
    return out


def draw_status_bar(frame: np.ndarray, results: list, colors: list, state: State, fps: float) -> np.ndarray:
    """شريط أسفل الصورة: الكلمات الموجودة بألوان خطوطها، وغير الموجودة بلون رمادي، والحالة، وFPS.
    الدخل : frame، results، colors، state، fps.
    الخرج : صورة BGR بنفس الحجم.
    """
    out = frame.copy()
    h, w = out.shape[:2]
    font = cv.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, w / 1600)                       # حجم الخط حسب عرض الصورة
    thick = 2 if w >= 960 else 1
    line_h = int(34 * scale / 0.8)                   # ارتفاع سطر الكتابة
    pad = 12                                         # مسافة فاضية حوالين الكتابة
    gap = int(22 * scale / 0.8)                      # المسافة بين كلمة وكلمة

    # 1) النص يلي عاليمين: الحالة والسرعة
    state_name = state.value if hasattr(state, "value") else str(state)
    right_text = f"{state_name} | {fps:.1f} FPS"
    (rw, _), _ = cv.getTextSize(right_text, font, scale, thick)
    right_x = w - pad - rw
    max_x = right_x - gap                            # الكلمات ما لازم توصل لهون

    # 2) منرتّب الكلمات بأسطر: إذا ما وسعت بالسطر، منكمّل بالسطر يلي بعده
    items = []                                       # (النص، اللون، موجودة؟، x، رقم السطر)
    x, row = pad, 0
    for i, res in enumerate(results):
        text = res.word + ("?" if getattr(res, "uncertain", False) else "")   # الكلمة مع شك: علامة ؟
        (tw, _), _ = cv.getTextSize(text, font, scale, thick)
        if x + tw > max_x and x > pad:
            x, row = pad, row + 1
        color = colors[i] if (res.found and i < len(colors)) else (150, 150, 150)   # رمادي للمو ملقاية
        items.append((text, color, res.found, x, row, tw))
        x += tw + gap
    rows_count = (items[-1][4] + 1) if items else 1
    bar_h = rows_count * line_h + 2 * pad

    # 3) المستطيل الغامق تحت (نص شفاف: 75% أسود)
    y_top = h - bar_h
    out[y_top:] = (out[y_top:] * 0.25).astype(np.uint8)

    # 4) الكلمات
    for text, color, found, x, row, tw in items:
        y = y_top + pad + (row + 1) * line_h - int(line_h * 0.25)     # خط الكتابة الأساسي لهالسطر
        cv.putText(out, text, (x, y), font, scale, color, thick, cv.LINE_AA)
        if not found:                                # المو ملقاية: خط بالنص (مشطوبة)
            mid = y - int(line_h * 0.3)
            cv.line(out, (x, mid), (x + tw, mid), color, thick, cv.LINE_AA)

    # 5) الحالة والسرعة عاليمين بأول سطر
    y = y_top + pad + line_h - int(line_h * 0.25)
    cv.putText(out, right_text, (right_x, y), font, scale, (255, 255, 255), thick, cv.LINE_AA)
    return out


def draw_debug(frame: np.ndarray, grid: Optional[Grid], readings: Optional[list]) -> np.ndarray:
    """وضع Debug: الزوايا والمربعات المرشحة ونقاط التتبع والحروف المقروءة فوق كل خلية.
    الدخل : frame، grid، readings.
    الخرج : صورة BGR.
    """
    out = frame.copy()
    font = cv.FONT_HERSHEY_SIMPLEX
    cv.putText(out, "DEBUG", (10, out.shape[0] // 2), font, 0.7, (0, 255, 255), 2, cv.LINE_AA)
    if grid is None:                                 # ما في شبكة: منكتب هيك وبس
        cv.putText(out, "no grid", (10, out.shape[0] // 2 + 30), font, 0.7, (0, 255, 255), 2, cv.LINE_AA)
        return out

    # 1) إطار الشبكة: خط بين الزوايا الأربعة
    pts = np.int32(np.round(grid.corners)).reshape(-1, 1, 2)
    cv.polylines(out, [pts], True, (0, 255, 255), 2, cv.LINE_AA)

    # 2) كل زاوية: دائرة واسمها، لنتأكد إنو الترتيب صح (TL، TR، BR، BL)
    for (x, y), name in zip(grid.corners, ["TL", "TR", "BR", "BL"]):
        p = (int(round(x)), int(round(y)))
        cv.circle(out, p, 7, (0, 0, 255), -1, cv.LINE_AA)
        cv.putText(out, name, (p[0] + 8, p[1] - 8), font, 0.6, (0, 0, 255), 2, cv.LINE_AA)

    # 3) مركز كل خلية: نقطة صغيرة، وإذا في قراءات منكتب الحرف المقروء جنبها
    centers = getattr(grid, "centers", None)
    if centers is not None:
        for r in range(grid.rows):
            for c in range(grid.cols):
                x, y = centers[r, c]
                p = (int(round(x)), int(round(y)))
                cv.circle(out, p, 2, (255, 0, 255), -1)
                if readings is not None:
                    cell = readings[r][c]
                    color = (0, 200, 0) if cell.confidence >= 0.6 else (0, 0, 255)   # أخضر = متأكد، أحمر = مو متأكد
                    cv.putText(out, cell.letter, (p[0] + 3, p[1] - 3), font, 0.4, color, 1, cv.LINE_AA)
    return out


def reprojection_error(drawn_corners: np.ndarray, true_corners: np.ndarray) -> float:
    """دقة الإسقاط: متوسط المسافة بين الزوايا المرسومة والحقيقية.
    الدخل : مصفوفتان (4, 2). الخرج : بكسل (float).
    """
    diff = np.float64(drawn_corners) - np.float64(true_corners)    # الفرق لكل زاوية (dx, dy)
    dist = np.sqrt((diff ** 2).sum(axis=1))                          # المسافة لكل زاوية: فيثاغورث
    return float(dist.mean())                                        # المتوسط للزوايا الأربعة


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