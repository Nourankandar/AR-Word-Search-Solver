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
    raise NotImplementedError


def find_exact(letters: list, word: str) -> list:
    """بحث دقيق بالاتجاهات الثمانية مع التأكد من عدم الخروج من الشبكة.
    الكلمة المتناظرة (Palindrome) لا تُسجّل مرتين بالخلايا نفسها، والكلمة المكررة تُسجّل كل مواضعها.
    الدخل : letters مصفوفة حروف rows x cols، word.
    الخرج : قائمة مواضع، كل موضع (start (r, c)، direction (dr, dc)، cells [(r, c), ...]). فاضية إذا ما وُجدت.
    """
    raise NotImplementedError


def find_tolerant(readings: list, word: str, max_errors: int = 2, low_conf: float = 0.6) -> Optional[tuple]:
    """للكلمات المفقودة فقط: يسمح بحرف أو حرفين غلط، بشرط أن الخلية ثقتها < low_conf
    والحرف المطلوب من أفضل 3 فيها.
    الدخل : readings، word، max_errors، low_conf.
    الخرج : (start، direction، cells) أو None.
    """
    raise NotImplementedError


def search_words(readings: list, words: list) -> list:
    """البحث عن كل الكلمات: find_exact أولاً، وإذا ما وُجدت find_tolerant مع uncertain = True.
    الدخل : readings، words من load_words.
    الخرج : قائمة WordResult بنفس ترتيب words.
    """
    raise NotImplementedError


def choose_orientation(grid: Grid, frame: np.ndarray, templates: dict, words: list) -> tuple:
    """تجريب 4 دورانات (rotate_grid ثم read_grid ثم search_words) واختيار الذي يجد كلمات أكثر
    (عند التساوي: مجموع الثقة الأعلى).
    الدخل : grid، frame، templates، words.
    الخرج : (best_grid، readings، results).
    """
    raise NotImplementedError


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
