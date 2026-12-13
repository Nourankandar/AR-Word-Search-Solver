from dataclasses import dataclass
import numpy as np

CELL = 64  # cell size in the warped image

@dataclass
class Grid:
    corners: np.ndarray  # 4x2 float32: TL, TR, BR, BL
    H: np.ndarray        # frame -> warped
    H_inv: np.ndarray    # warped -> frame
    rows: int
    cols: int
    warped: np.ndarray   # gray, size (rows*CELL, cols*CELL)

@dataclass
class Letter:
    char: str
    confidence: float    # 0..1
    top3: list           # [(char, score), ...]

@dataclass
class Match:
    word: str
    found: bool
    cells: list          # [(row, col), ...] from first letter to last
    uncertain: bool = False