"""
contract.py: العقد المشترك بين كل الملفات.
المسؤول: الكل (ممنوع يتغير بدون موافقة مسؤول الدمج)
اصطلاحات:
    - الصور NumPy uint8: الملوّنة BGR بشكل (h, w, 3)، والرمادية (h, w).
    - النقطة (x, y): x = العمود، y = الصف، والفهرسة img[y, x]. الخلية (r, c).
    - الزوايا (4, 2) float32: أعلى يسار، أعلى يمين، أسفل يمين، أسفل يسار.
    - H: من الصورة الأصلية إلى الشبكة المستقيمة. H_inv بالعكس. حجم الخلية بعد التقويم CELL = 64.
الدخل والخرج لكل تابع مكتوب فوقه. لا تغيّروا الأسماء أو شكل الدخل والخرج بدون موافقة مسؤول الدمج.
الاختبار: python tests/(كل الاختبارات)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

CELL = 64                     # حجم الخلية بعد التقويم (بكسل)
TEMPLATE_SIZE = 32            # حجم قالب الحرف (بكسل)
DETECT_WIDTH = 640            # عرض النسخة المصغّرة لكشف الشبكة
DIRECTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]   # (dr, dc)



@dataclass
class Grid:
    """خرج كشف الشبكة (T2). يستعمله T3 وT4 وT5."""
    corners: np.ndarray          # (4, 2) float32، زوايا الحد الداخلي للإطار بالصورة الأصلية، بالترتيب المتفق عليه
    H: np.ndarray                # (3, 3) float64، من الصورة الأصلية إلى الشبكة المستقيمة
    H_inv: np.ndarray            # (3, 3) float64، من الشبكة المستقيمة إلى الصورة الأصلية
    rows: int                    # عدد الصفوف (8 إلى 16)
    cols: int                    # عدد الأعمدة (8 إلى 16)
    warped: np.ndarray           # (rows * CELL, cols * CELL, 3) uint8، الشبكة مستقيمة كأنها مصوّرة من فوق
    centers: np.ndarray          # (rows, cols, 2) float32، مركز كل خلية بإحداثيات الصورة الأصلية


@dataclass
class CellReading:
    """خرج قراءة خلية واحدة (T3)."""
    letter: str                  # الحرف الأفضل 'A'..'Z'، أو '?' إذا الخلية فاضية
    confidence: float            # 0.0 إلى 1.0
    top3: list                   # أفضل 3 مرشحين: [('Q', 0.81), ('O', 0.79), ('G', 0.55)]


@dataclass
class WordResult:
    """خرج البحث عن كلمة واحدة (T3 بحث)."""
    word: str                    # الكلمة بأحرف كبيرة
    found: bool                  # موجودة أو لا
    uncertain: bool = False      # True إذا وُجدت بالبحث المتسامح (مع شك)
    start: Optional[tuple] = None        # (r, c) خلية الحرف الأول
    direction: Optional[tuple] = None    # (dr, dc) مثلاً (0, 1) يمين، (1, 1) قطري لتحت
    cells: list = field(default_factory=list)          # [(r, c), ...] خلايا الكلمة بالترتيب
    other_matches: list = field(default_factory=list)  # مواضع إضافية إذا الكلمة مكررة: [[(r, c), ...], ...]


class State(Enum):
    """حالات النظام (T4)."""
    SEARCH = "SEARCH"            # بدوّر على الشبكة
    LOCK = "LOCK"                # لقيتها، عم استنى تثبت
    READ = "READ"                # عم اقرأ الحروف (عدة Frames)
    TRACK = "TRACK"              # عم لاحق الورقة وارسم
    LOST = "LOST"                # ضاعت الورقة، رجوع لـ SEARCH
