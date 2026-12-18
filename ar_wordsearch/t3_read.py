"""
t3_read.py: T3، قراءة الحروف بالـ Template Matching.
المسؤول: P3

الدخل والخرج لكل تابع مكتوب فوقه. لا تغيّروا الأسماء أو شكل الدخل والخرج بدون موافقة مسؤول الدمج.
التجربة: python -m ar_wordsearch.t3_read   (أو زر Run بـ VSCode)
الاختبار: python tests/test_p3_letters.py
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
import glob
import os
from .contract import CELL, TEMPLATE_SIZE, CellReading, Grid


ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _ink(gray: np.ndarray) -> np.ndarray:
    """الحبر الغامق يصير أبيض 255 والورق أسود (Otsu + INV، المعمل 2)."""
    _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    return binary
# بهالتابع: قالب لكل حرف بكل خط. 4 خطوط = 4 قوالب لكل حرف (26 × 4 = 104 قالب)
def build_templates(font_paths: list, size: int = TEMPLATE_SIZE) -> dict:
    """توليد قوالب A..Z بـ 4 خطوط على الأقل (مرة وحدة)، كل حرف مقصوص على حدوده ومحطوط بوسط مربع بدون مط.
    الدخل : font_paths مسارات ملفات الخطوط، size حجم القالب.
    الخرج : {'A': [tpl1, tpl2, tpl3, tpl4], ...} كل tpl (size, size) uint8 (حبر أبيض على أسود).
    """
    # الخطوط من الكمبيوتر (ملفات TTF، على Windows بـ C:/Windows/Fonts). الـ PDF بيطلب 4 على الأقل.
    # بعدين match_letter بيقارن الحرف بكل قالب (matchTemplate، العلامة بين -1 و1)، ولكل حرف بياخد أعلى علامة بين خطوطه.
    from PIL import Image, ImageDraw, ImageFont                     # Pillow للرسم بس (مش لقراءة الحروف)
    templates = {ch: [] for ch in ALPHABET}                         # {'A': [], 'B': [], ...}
    for path in font_paths:
        font = ImageFont.truetype(path, 80)                         # 80 للحجم، مش للون. هو حجم الخط بالبكسل
        for ch in ALPHABET:
            canvas = Image.new("L", (130, 130), 255)                # لوحة رمادية بيضا 130×130
            ImageDraw.Draw(canvas).text((20, 10), ch, fill=0, font=font)   # نرسم الحرف بالأسود
            letter = _ink(np.array(canvas))                         # الحبر أبيض والورق أسود
            templates[ch].append(normalize_letter(letter, size))   # نفس تجهيز الخانات
    return templates


def save_templates(templates: dict, folder: str = "assets/templates") -> None:
    """الدخل : templates، folder. الخرج : لا شيء (صور PNG بأسماء مثل A_0.png)."""
    os.makedirs(folder, exist_ok=True)                          # اعمل المجلد إذا مش موجود
    for ch, images in templates.items():                        # لكل حرف وقوالبه
        for i, image in enumerate(images):                      # لكل قالب مع رقمه (0، 1، 2، 3)
            cv.imwrite(os.path.join(folder, f"{ch}_{i}.png"), image)


def load_templates(folder: str = "assets/templates") -> dict:
    """الدخل : folder. الخرج : نفس شكل build_templates (أو {} إذا المجلد فاضي)."""
    templates = {}
    for path in sorted(glob.glob(os.path.join(folder, "*_*.png"))):   # كل الصور اللي اسمها حرف_رقم
        ch = os.path.basename(path)[0]                                 # أول حرف من الاسم: 'A'
        templates.setdefault(ch, []).append(cv.imread(path, cv.IMREAD_GRAYSCALE))
    return templates
"""
assets/templates/
├── A_0.png    ← A بالخط الأول (Arial)
├── A_1.png    ← A بالخط التاني (Verdana)
├── A_2.png    ← A بالخط التالت (Tahoma)
├── A_3.png    ← A بالخط الرابع (Calibri)
"""


def normalize_letter(binary_letter: np.ndarray, size: int = TEMPLATE_SIZE) -> np.ndarray:
    """نفس تجهيز القوالب بالضبط: قص على الحدود، تكبير مع حفظ النسبة، وضع بالوسط.
    الدخل : binary_letter صورة أبيض وأسود فيها الحرف.
    الخرج : (size, size) uint8.
    normalize_letter بياخد صورة فيها حرف (بأي حجم وبأي مكان)، وبيرجّعها بشكل موحّد: الحرف مقصوص على قدّه، ومصغّر بنفس نسبته، ومحطوط بنص مربع 32×32. وهيك أي حرف (من قالب أو من خانة) بيصير جاهز للمقارنة
    """
    ys, xs = np.nonzero(binary_letter)                              # أماكن الحبر
    out = np.zeros((size, size), np.uint8)
    if len(xs) == 0:                                                # ما في حبر
        return out
    crop = binary_letter[ys.min():ys.max() + 1, xs.min():xs.max() + 1]   # قص على حدود الحرف
    h, w = crop.shape
    factor = (size - 4) / max(h, w)                                 # نفس النسبة للطول والعرض (بدون مط)
    new_w, new_h = max(1, round(w * factor)), max(1, round(h * factor))
    crop = cv.resize(crop, (new_w, new_h), interpolation=cv.INTER_AREA)
    y0, x0 = (size - new_h) // 2, (size - new_w) // 2               # بالوسط
    out[y0:y0 + new_h, x0:x0 + new_w] = crop
    return out

"""
بياخد صورة خانة من الشبكة (64×64)، وبيطلّع منها الحرف بس: بيشيل خطوط الشبكة والغبار وبقايا الإطار، وبيرجّعه جاهز 32×32 للمقارنة. وإذا الخانة فاضية بيرجّع None.
"""
def extract_letter(cell_bgr: np.ndarray) -> Optional[np.ndarray]:
    """قص 10% من الأطراف، Otsu، connectedComponentsWithStats، تجاهل النقط والبقع اللاصقة بالحافة،
    أخذ أكبر بقعة قريبة من المركز، ثم normalize_letter.
    الدخل : cell_bgr صورة الخلية (CELL, CELL, 3).
    الخرج : (32, 32) uint8 أو None إذا ما في حبر كافي (خلية فاضية أو مغطاة).
    """
    # 1. رمادي
    gray = cv.cvtColor(cell_bgr, cv.COLOR_BGR2GRAY) if cell_bgr.ndim == 3 else cell_bgr

    # 2. قص 10% من كل طرف (بقايا الإطار والجيران)
    m = int(0.1 * gray.shape[0])                                     # 64 × 0.1 = 6 بكسل
    gray = gray[m:-m, m:-m]                                          # صارت 52×52

    # 3. خانة فاضية؟ (ما في فرق بين الأغمق والأفتح)
    # ليش هالفحص قبل Otsu؟ Otsu دايمًا بيقسم الصورة لقسمين، حتى لو كانت ورقة بيضا فاضية. فكان رح يطلّع "حرف" من الحبيبات والضجيج.
    if int(gray.max()) - int(gray.min()) < 40:
        return None

    # 4. أبيض وأسود: الحبر أبيض
    binary = _ink(gray)                                              # Otsu + INV

    # 5. فصل البقع (Connected Components): بيعطي كل بقعة بيضا متصلة رقم
    count, labels, stats, centroids = cv.connectedComponentsWithStats(binary)
    h, w = binary.shape

    # 6. اختيار بقعة الحرف
    best, best_score = None, -np.inf
    for i in range(1, count):                                        # 0 = الخلفية
        x, y, bw, bh, area = stats[i]
        if area < 0.01 * h * w:                                      # نقطة صغيرة (غبار)
            continue
        touches_edge = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        if touches_edge and area < 0.05 * h * w:                     # قطعة إطار على الحافة
            continue
        distance = np.hypot(centroids[i][0] - w / 2, centroids[i][1] - h / 2)
        score = area - 3 * distance                                  # كبيرة وقريبة من المركز
        if score > best_score:
            best, best_score = i, score
    if best is None:
        return None

    # 7. صورة فيها الحرف بس
    letter = np.zeros_like(binary)
    cx, cy = centroids[best]
    for i in range(1, count):                                        # نضيف القطع الكبيرة القريبة (حرف بقطعتين)
        near = np.hypot(centroids[i][0] - cx, centroids[i][1] - cy) < 0.4 * w
        if i == best or (stats[i][4] > 0.02 * h * w and near):
            letter[labels == i] = 255

    # 8. نفس تجهيز القوالب
    return normalize_letter(letter)
"""
match_letter بياخد الحرف اللي طلّعناه من الخانة (32×32)، وبيقارنه بكل القوالب (104)، وبيرجّع لكل حرف من الـ 26 قديش بيشبهه، مرتبين من الأكتر شبه للأقل.
"""
def _template_matrix(templates: dict) -> tuple:
    """كل القوالب كمصفوفة وحدة (N × 1024)، كل سطر قالب مطروح منه متوسطه ومقسوم على طوله. بتنعمل مرة وحدة."""
    key = id(templates)
    if key not in _matrix_cache:
        _matrix_cache.clear()
        names, rows = [], []
        for ch, imgs in templates.items():
            for image in imgs:
                v = image.astype(np.float32).ravel()
                v -= v.mean()
                rows.append(v / (np.linalg.norm(v) + 1e-6))
                names.append(ch)
        _matrix_cache[key] = (names, np.stack(rows))
    return _matrix_cache[key]


def match_letter(letter: np.ndarray, templates: dict) -> list:
    """matchTemplate بـ TM_CCOEFF_NORMED مع كل القوالب، ولكل حرف أعلى علامة بين الخطوط.
    الدخل : letter (32, 32)، templates.
    الخرج : 26 زوج مرتبة تنازلياً: [('O', 0.83), ('Q', 0.80), ...].

    TM_CCOEFF_NORMED لما الحرف والقالب نفس الحجم (32×32) = معامل الارتباط بينهم:
        (الحرف − متوسطه) · (القالب − متوسطه) ÷ (طول الأول × طول التاني)
    فبدل 104 استدعاء لـ cv.matchTemplate، منحسبه للـ 104 قالب بضربة مصفوفة وحدة (نفس الأرقام بالضبط، أسرع بكتير).
    وللتأكد: cv.matchTemplate(letter, template, cv.TM_CCOEFF_NORMED)[0, 0] بيعطي نفس الرقم لأي قالب.
    """
    _template_features(templates)                                   # ميزات الشكل للقوالب (مرة وحدة)، لـ resolve_similar
    names, matrix = _template_matrix(templates)
    v = letter.astype(np.float32).ravel()
    v -= v.mean()
    values = matrix @ (v / (np.linalg.norm(v) + 1e-6))              # علامة كل القوالب مرة وحدة
    best = {}
    for ch, value in zip(names, values):
        best[ch] = max(best.get(ch, -1.0), float(value))            # أعلى علامة بين خطوط الحرف
    return sorted(best.items(), key=lambda item: -item[1])          # الأعلى أول

#الميزة الكبيرة: عدد الثقوب ما بيتغيّر مع الخط، ولا مع الحجم، ولا إذا الحرف مايل شوي. O بأي خط إلها ثقب واحد. فهي معلومة ثابتة بتساعد لما matchTemplate يكون متردد.
#بعد normalize_letter، التصغير بـ INTER_AREA بيعمل بكسلات رمادية على الحواف
#منتجاهل الثقوب الصغيرة كتير (أقل من 4 بكسل). هدول بيطلعوا من الضجيج أو من نقطة بيضا ضايعة جوّا الحرف
def count_holes(letter: np.ndarray) -> int:
    """عدد الثقوب بـ findContours و RETR_CCOMP (الأبناء).
    الدخل : letter (32, 32) حبر أبيض.
    الخرج : 0 أو 1 أو 2 (B = 2، A D O P Q R = 1).
    الحبر الأبيض: هو "الجسم"، وحده الخارجي ما إله أب.
الثقب (أسود جوّا الأبيض): هو "فتحة" بالجسم، فحدّها بيطلع ابن للحد الخارجي.
    """
    _, binary = cv.threshold(letter, 127, 255, cv.THRESH_BINARY)   # أبيض وأسود صافي
    contours, hierarchy = cv.findContours(binary, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:                                           # ما في ولا حد (صورة فاضية)
        return 0
    
    return sum(1 for i, contour in enumerate(contours)
               if hierarchy[0][i][3] != -1 and cv.contourArea(contour) > 4)   # إله أب = ثقب

"""
match_letter بيعطي علامات، بس أحيانًا حرفين بيطلعوا قريبين كتير، والغلط ممكن يربح:

C: 0.82   ← الأول (غلط)
O: 0.80   ← التاني (هو الصح)

matchTemplate بيشوف الشكل بشكل عام، فـ C وO بيتشابهوا (O هي C مسكّرة).

resolve_similar بيستعمل دليل تاني مستقل عن matchTemplate (ميزة تانية، Feature) حتى يحسم:

الحرف بالخانة فيه ثقب واحد. O فيها ثقب، وC ما فيها، فـO أرجح.

فبيزيد علامة الحرف اللي بيتطابق مع الدليل، وبينقّص علامة اللي ما بيتطابق، وبيرجّع يرتّب.
"""
HOLES = {"B": 2, "A": 1, "D": 1, "O": 1, "P": 1, "Q": 1, "R": 1}   # عدد الثقوب (الباقي 0)
ZONES = 4                    # شبكة 4×4 لتوزيع الحبر جوّا الحرف
FEATURE_WEIGHT = 0.6         # قديش ميزات الشكل بتأثر على العلامة (جرّبناه: 0.6 الأحسن)
_feature_cache = {}          # ميزات القوالب، بتنحسب مرة وحدة
_matrix_cache = {}           # القوالب كمصفوفة وحدة لـ match_letter السريع


def _shape_features(letter: np.ndarray) -> np.ndarray:
    """ميزة تانية غير matchTemplate: شكل الحرف كأرقام.
    - Aspect Ratio: العرض ÷ الطول (I رفيع، W عريض). الـ PDF بيذكرها بالاسم.
    - كثافة الحبر بكل مربع من شبكة 4×4: وين الحبر جوّا الحرف (رجل R، وقاعدة L، وخط E الأوسط تبع F ...).
    الخرج: 17 رقم بين 0 و1.
    """
    ys, xs = np.nonzero(letter > 127)
    if len(xs) == 0:
        return np.zeros(ZONES * ZONES + 1, np.float32)
    aspect = (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)
    crop = letter[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32) / 255
    zones = cv.resize(crop, (ZONES, ZONES), interpolation=cv.INTER_AREA).ravel()
    return np.concatenate([[min(aspect, 2.0) / 2.0], zones]).astype(np.float32)


def _template_features(templates: dict) -> dict:
    """ميزات الشكل لكل قالب: {'A': [4 مصفوفات]، ...}. بتنحسب مرة وحدة لكل مجموعة قوالب."""
    key = id(templates)
    if key not in _feature_cache:
        _feature_cache.clear()
        _feature_cache[key] = {ch: [_shape_features(t) for t in images] for ch, images in templates.items()}
    return _feature_cache[key]


def resolve_similar(letter: np.ndarray, scores: list) -> list:
    """إعادة ترتيب الحروف المتشابهة بـ Feature ثانية (الـ PDF: "Holes أو Aspect Ratio").
    الدخل : letter (32, 32)، scores من match_letter.
    الخرج : نفس الشكل بعد التعديل.

    بنعدّل علامة أقوى 4 مرشحين بس، بأدلة مستقلة عن matchTemplate:
      1. عدد الثقوب      : O D Q (1) مقابل C G U (0)، وB (2) مقابل R P (1) وE (0). ما بيتغيّر مع الخط.
      2. رجل R            : حبر تحت يمين. R إلها، وP لا (نفس الثقوب، فالثقوب ما بتفرّق بينهم).
      3. ذيل Q            : حبر تحت الدائرة. بنزيد Q بس إذا الذيل واضح (بعض الخطوط ذيلها صغير).
      4. ساق J            : نص J مزاح لليمين (لأن الخطّافة لتحت يسار)، وI بالنص تمامًا.
                            بالقوالب: I دايمًا <= 15.5 وJ غالبًا >= 16.6. فالحد 16.3.
      5. ميزات الشكل      : Aspect Ratio + توزيع الحبر 4×4، ومنقارنها مع قوالب نفس الحرف.
                            المرشح الأقرب بشكله ما بينقص، والأبعد بينقص. بتساعد بـ M/N وE/F وI/L وU/V.
    التعديلات صغيرة: إذا matchTemplate متأكد ما منقلب النتيجة، منحسم بس لما المرشحين قراب.
    """
    holes = count_holes(letter)
    leg = letter[20:, 20:].mean() / 255                              # الزاوية تحت يمين: رجل R
    tail = letter[28:, 20:28].mean() / 255                           # تحت الدائرة: ذيل Q
    middle = letter[8:20].astype(np.float32).sum(axis=0)             # حبر الصفوف النص، عمود عمود
    stem = float((middle * np.arange(32)).sum() / (middle.sum() + 1e-6))   # وين الساق: 15.5 = بالنص
    top4 = {ch for ch, _ in scores[:4]}
    features = _feature_cache[next(iter(_feature_cache))] if _feature_cache else None
    mine = _shape_features(letter)
    distance = {}
    if features:                                                     # قديش شكل الحرف بعيد عن قوالب كل مرشح
        for ch, _ in scores[:4]:
            distance[ch] = min(float(np.abs(mine - f).mean()) for f in features[ch])
        nearest = min(distance.values())
    adjusted = []
    for i, (ch, score) in enumerate(scores):
        if i < 4:                                                    # نعدّل بس أقوى 4 مرشحين
            score += 0.05 if HOLES.get(ch, 0) == holes else -0.05    # 1. الثقوب
            if ch == "R":                                            # 2. R إلها رجل
                score += 0.05 if leg > 0.1 else -0.05
            elif ch == "P":                                          #    P تحتها فاضي
                score += 0.05 if leg <= 0.1 else -0.05
            if tail >= 0.14 and ch in ("Q", "O"):                    # 3. ذيل واضح: Q
                score += 0.05 if ch == "Q" else -0.05
            if ch in ("I", "J") and {"I", "J"} <= top4:              # 4. I بالنص، وJ ساقها يمين
                j_like = stem > 16.3
                score += 0.05 if (ch == "J") == j_like else -0.05
            if features:                                             # 5. ميزات الشكل
                score -= FEATURE_WEIGHT * (distance[ch] - nearest)
        adjusted.append((ch, score))
    return sorted(adjusted, key=lambda item: -item[1])             # نرتّب من جديد


def read_cell(cell_bgr: np.ndarray, templates: dict) -> CellReading:
    """قراءة خلية واحدة: extract_letter ثم match_letter ثم resolve_similar.
    الثقة تنزل إذا الأول والثاني قريبين. خلية فاضية: letter = '?' وconfidence = 0.
    الدخل : cell_bgr (CELL, CELL, 3)، templates.
    الخرج : CellReading.
    """
    # 1. طلّع الحرف من الخانة
    letter = extract_letter(cell_bgr)
    if letter is None:                                               # خانة فاضية أو مغطاة
        return CellReading("?", 0.0, [("?", 0.0)] * 3)

    # 2. قارن مع القوالب، وصحّح المتشابهة
    scores = resolve_similar(letter, match_letter(letter, templates))

    # 3. الثقة
    first, second = scores[0][1], scores[1][1]
    margin = min(1.0, 0.5 + 5 * (first - second))                    # الفرق صغير = شك
    confidence = float(np.clip(first, 0, 1) * margin)

    return CellReading(scores[0][0], confidence, scores[:3])

def read_grid(grid: Grid, templates: dict) -> list:
    """قراءة كل الخلايا من grid.warped.
    الدخل : grid، templates.
    الخرج : readings مصفوفة rows x cols من CellReading (قائمة قوائم).
    """
    return [[read_cell(grid.warped[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL], templates)
             for c in range(grid.cols)]
            for r in range(grid.rows)]


def letters_of(readings: list) -> list:
    """الدخل : readings. الخرج : مصفوفة rows x cols من الحروف فقط [['C', 'A', ...], ...]."""
    return [[cell.letter for cell in row] for row in readings]


def confusion_matrix(true_letters: list, predicted: list) -> tuple:
    """تقييم القارئ على Snapshots محلولة باليد.
    الدخل : true_letters وpredicted قائمتا حروف بنفس الطول.
    الخرج : (matrix (26, 26) int، accuracy float، most_confused [(('O', 'Q'), 7), ...]).
    """
    matrix = np.zeros((26, 26), int)                                 # الصف = الصحيح، العمود = المقروء
    for true, guess in zip(true_letters, predicted):
        if true in ALPHABET and guess in ALPHABET:                   # منتجاهل '?'
            matrix[ALPHABET.index(true), ALPHABET.index(guess)] += 1
    accuracy = float(np.trace(matrix) / max(matrix.sum(), 1))        # القطر = الصح
    pairs = [((ALPHABET[i], ALPHABET[j]), int(matrix[i, j]))
             for i in range(26) for j in range(26) if i != j and matrix[i, j]]
    pairs.sort(key=lambda item: -item[1])                            # الأكتر تلخبط أول
    return matrix, accuracy, pairs


def error_report(true_grid: list, readings: list) -> list:
    """للتقرير ("حلّلوا خمسة أخطاء على الأقل"): كل غلطة مع مكانها وثقتها وأفضل 3.
    الدخل : true_grid مصفوفة الحروف الصحيحة (rows × cols)، readings من read_grid.
    الخرج : [{'cell': (r, c), 'true': 'Q', 'read': 'O', 'confidence': 0.42, 'top3': [...], 'sure': False}, ...]
            مرتبة: الغلط الواثق أول (sure = True، الأخطر، لأن البحث المتسامح ما بيصلّحه).
    """
    errors = []
    for r, (true_row, row) in enumerate(zip(true_grid, readings)):
        for c, (true, cell) in enumerate(zip(true_row, row)):
            if cell.letter != true:
                errors.append({"cell": (r, c), "true": true, "read": cell.letter, "confidence": round(cell.confidence, 2),
                               "top3": [(ch, round(score, 2)) for ch, score in cell.top3], "sure": cell.confidence >= 0.6})
    return sorted(errors, key=lambda e: (not e["sure"], -e["confidence"]))

# =====================================================================================
# التجربة: python -m ar_wordsearch.t3_read  (أو زر Run بـ VSCode)
# أول مرة بتبني القوالب وبتحفظها بـ assets/templates. بعدين بتقرأ ورقة المثال وبقارن مع الحروف الصحيحة.
# الشبكة من detect_grid الحقيقي إذا انكتب، وإلا من البديل الوهمي (فما بتستنى P2).
# =====================================================================================
def _demo():
    import glob as _glob
    import os as _os
    from .fakes import asset, dep, show, FAKE_LETTERS
    templates = load_templates("assets/templates")
    if not templates:
        candidates = [  # نفس ترتيب tests/test_data.py. أنواع مختلفة: Sans، Serif، Mono، Sans (بتغطي خطوط أكتر يوم التقييم)
            "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/georgiab.ttf", "C:/Windows/Fonts/courbd.ttf",
            "C:/Windows/Fonts/verdanab.ttf", "C:/Windows/Fonts/tahomabd.ttf", "C:/Windows/Fonts/calibrib.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
            "/System/Library/Fonts/Supplemental/Courier New Bold.ttf", "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
        fonts = [f for f in candidates if _os.path.exists(f)]
        fonts += [f for f in sorted(_glob.glob("/usr/share/fonts/**/*Bold.ttf", recursive=True)) if f not in fonts]
        fonts = fonts[:4]                                            # 4 خطوط من أنواع مختلفة (الـ PDF: 4 على الأقل)
        print("building templates from:", fonts)
        templates = build_templates(fonts)
        save_templates(templates, "assets/templates")
    frame = cv.imread(asset("sample_frame.png"))
    grid = dep("t2_grid", "detect_grid")(frame)
    readings = read_grid(grid, templates)
    right = 0
    for r, row in enumerate(readings):
        line = ""
        for c, cell in enumerate(row):
            ok = cell.letter == FAKE_LETTERS[r][c]
            right += ok
            line += f" {cell.letter}" if ok else f"[{cell.letter}]"
        print(line)
    print(f"{right} / 144 right (wrong ones are in [ ])")
    for e in error_report([list(row) for row in FAKE_LETTERS], readings)[:5]:
        print("  error:", e)
    show("T3: the grid you read", grid.warped)


if __name__ == "__main__":
    from .fakes import run_demo
    run_demo(_demo)