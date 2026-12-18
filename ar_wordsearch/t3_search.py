"""
t3_search.py: T3، البحث عن الكلمات واختيار اتجاه الورقة.
المسؤول: P1

الدخل والخرج لكل تابع مكتوب فوقه. لا تغيّروا الأسماء أو شكل الدخل والخرج بدون موافقة مسؤول الدمج.
التجربة: python -m ar_wordsearch.t3_search   (أو زر Run بـ VSCode)
الاختبار: python tests/test_p1_video_search.py (قسم البحث)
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

import numpy as np

from .contract import DIRECTIONS, Grid, WordResult
from .fakes import dep

# من ملفات P2 وP3: الحقيقي إذا انكتب، وإلا البديل الوهمي (فما بتستنى حدا)
rotate_grid = dep("t2_grid", "rotate_grid")
read_grid = dep("t3_read", "read_grid")
letters_of = dep("t3_read", "letters_of")



def load_words(path: str) -> list:
    """الدخل : path ملف نصي، كلمة بكل سطر.
    الخرج : قائمة كلمات بأحرف كبيرة، بدون فراغات وبدون أسطر فاضية وبدون تكرار.
    """
    words, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            word = "".join(line.split()).upper()     # شيل كل الفراغات (حتى يلي بالنص) وكبّر الحروف
            if word and word not in seen:            # تجاهل الأسطر الفاضية والمكرر
                seen.add(word)
                words.append(word)
    return words


def _cells_along(r: int, c: int, dr: int, dc: int, n: int, rows: int, cols: int) -> Optional[list]:
    """خلايا n حرف تبدأ من (r, c) وتمشي بالاتجاه (dr, dc).
    الخرج: [(r, c), ...]، أو None إذا آخر خلية طالعة برّا الشبكة.
    (يكفي نفحص الأخيرة: المشي بخط مستقيم، فإذا الأولى والأخيرة جوّا، الكل جوّا.)
    """
    r_end, c_end = r + (n - 1) * dr, c + (n - 1) * dc
    if not (0 <= r_end < rows and 0 <= c_end < cols):
        return None
    return [(r + i * dr, c + i * dc) for i in range(n)]


def find_exact(letters: list, word: str) -> list:
    """بحث دقيق بالاتجاهات الثمانية مع التأكد من عدم الخروج من الشبكة.
    الكلمة المتناظرة (Palindrome) لا تُسجّل مرتين بالخلايا نفسها، والكلمة المكررة تُسجّل كل مواضعها.
    الدخل : letters مصفوفة حروف rows x cols، word.
    الخرج : قائمة مواضع، كل موضع (start (r, c)، direction (dr, dc)، cells [(r, c), ...]). فاضية إذا ما وُجدت.
    """
    rows = len(letters)
    cols = len(letters[0]) if rows else 0
    n = len(word)
    if n == 0:
        return []

    matches = []
    seen = set()                                   # مجموعات الخلايا يلي سجّلناها (لـ LEVEL)
    for r in range(rows):
        for c in range(cols):
            if letters[r][c] != word[0]:           # لازم الخلية تكون أول حرف بالكلمة
                continue
            for dr, dc in DIRECTIONS:
                cells = _cells_along(r, c, dr, dc, n, rows, cols)
                if cells is None:                  # الكلمة بتطلع برّا الشبكة بهالاتجاه
                    continue
                if all(letters[rr][cc] == ch for (rr, cc), ch in zip(cells, word)):
                    key = frozenset(cells)         # نفس الخلايا بغض النظر عن الاتجاه
                    if key in seen:                # LEVEL من الجهة التانية: نفس المكان، لا تسجّلها مرتين
                        continue
                    seen.add(key)
                    matches.append(((r, c), (dr, dc), cells))
    return matches


def find_tolerant(readings: list, word: str, max_errors: int = 2, low_conf: float = 0.6) -> Optional[tuple]:
    """للكلمات المفقودة فقط: يسمح بحرف أو حرفين غلط، بشرط أن الخلية ثقتها < low_conf
    والحرف المطلوب من أفضل 3 فيها.
    الدخل : readings، word، max_errors، low_conf.
    الخرج : (start، direction، cells) أو None.
    """
    rows = len(readings)
    cols = len(readings[0]) if rows else 0
    n = len(word)
    max_errors = min(max_errors, (n - 1) // 2)     # كلمة قصيرة: لازم أغلب حروفها صح، وإلا منكون عم نخترعها
    if n == 0 or max_errors < 1:
        return None

    best = None                                    # (عدد الأغلاط، -مجموع الثقة، الموضع)
    for r in range(rows):
        for c in range(cols):
            for dr, dc in DIRECTIONS:
                cells = _cells_along(r, c, dr, dc, n, rows, cols)
                if cells is None:
                    continue
                errors, score = 0, 0.0
                for (rr, cc), ch in zip(cells, word):
                    cell = readings[rr][cc]
                    if cell.letter == ch:          # الحرف صح
                        score += cell.confidence
                        continue
                    # الحرف غلط: منسامحه بس إذا القارئ كان مو متأكد، والحرف المطلوب من تخميناته الـ 3
                    alt = _top3_score(cell.top3, ch)
                    if cell.confidence >= low_conf or alt is None:
                        errors = n + 1             # مرفوض
                        break
                    errors += 1
                    score += alt
                    if errors > max_errors:
                        break
                if errors == 0 or errors > max_errors:
                    continue
                candidate = (errors, -score, ((r, c), (dr, dc), cells))
                if best is None or candidate[:2] < best[:2]:   # أقل أغلاط، وبعدين أعلى ثقة
                    best = candidate
    return best[2] if best else None


def _top3_score(top3: list, ch: str) -> Optional[float]:
    """نسبة الشبه للحرف ch إذا كان من أفضل 3، وإلا None."""
    for cand, score in top3:
        if cand == ch:
            return float(score)
    return None


def search_words(readings: list, words: list) -> list:
    """البحث عن كل الكلمات: find_exact أولاً، وإذا ما وُجدت find_tolerant مع uncertain = True.
    الدخل : readings، words من load_words.
    الخرج : قائمة WordResult بنفس ترتيب words.
    """
    letters = [[cell.letter for cell in row] for row in readings]   # جدول حروف بس، للبحث الدقيق
    results = []
    for word in words:
        matches = find_exact(letters, word)
        if matches:
            start, direction, cells = matches[0]
            others = [list(m[2]) for m in matches[1:]]               # إذا الكلمة مكررة
            results.append(WordResult(word, True, False, start, direction, list(cells), others))
            continue
        hit = find_tolerant(readings, word)
        if hit is not None:
            start, direction, cells = hit
            results.append(WordResult(word, True, True, start, direction, list(cells)))   # لقيناها بس مع شك
        else:
            results.append(WordResult(word, False))                   # مو موجودة: ما منخترعها
    return results


def choose_orientation(grid: Grid, frame: np.ndarray, templates: dict, words: list) -> tuple:
    """تجريب 4 دورانات (rotate_grid ثم read_grid ثم search_words) واختيار الذي يجد كلمات أكثر
    (عند التساوي: مجموع الثقة الأعلى).
    الدخل : grid، frame، templates، words.
    الخرج : (best_grid، readings، results).
    """
    best = None                                     # أحسن اتجاه لهلأ: (درجته، الشبكة، القراءات، النتائج)
    for k in range(4):                              # k = 0، 1، 2، 3 يعني 0°، 90°، 180°، 270°
        if k == 0:
            g = grid                                # الاتجاه الأول: الشبكة متل ما هي
        else:
            g = rotate_grid(grid, k, frame)         # دوّر الشبكة k ربع دورة (من P2)
        readings = read_grid(g, templates)          # اقرأ الحروف بهالاتجاه (من P3)
        results = search_words(readings, words)     # دوّر على الكلمات (تابعنا)

        sure = 0                                    # كم كلمة لقينا وهي أكيدة
        for res in results:
            if res.found and not res.uncertain:
                sure += 1

        total_conf = 0.0                            # مجموع ثقة كل الخانات
        for row in readings:
            for cell in row:
                total_conf += cell.confidence

        score = (sure, total_conf)                  # منقارن بالكلمات الأكيدة أول، وإذا تعادلوا بالثقة
        if best is None or score > best[0]:
            best = (score, g, readings, results)

    _, best_grid, best_readings, best_results = best
    return best_grid, best_readings, best_results


# =====================================================================================
# التجربة: python -m ar_wordsearch.t3_search  (أو زر Run بـ VSCode)
# بتبحث عن كلمات words.txt بحروف ورقة المثال (حروف وهمية صحيحة، فما بتستنى P3).
# =====================================================================================
def _demo():
    from .fakes import FAKE_LETTERS, FAKE_ANSWERS
    from .contract import CellReading
    readings = [[CellReading(ch, 0.95, [(ch, 0.95), ("?", 0.1), ("?", 0.05)]) for ch in row] for row in FAKE_LETTERS]
    words = load_words("words.txt")
    print("words:", words)
    for res in search_words(readings, words):
        want = FAKE_ANSWERS.get(res.word)
        right = (want is None and not res.found) or (want is not None and res.found and res.start == want[0] and res.direction == want[1])
        print(f"{'OK ' if right else 'BAD'} {res.word:<8} found={res.found} start={res.start} direction={res.direction} uncertain={res.uncertain}")


if __name__ == "__main__":
    from .fakes import run_demo
    run_demo(_demo)