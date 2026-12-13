"""
اختبارات P3: قراءة الحروف (T3).
التشغيل (من مجلد project):  python tests/test_p3_letters.py
مستقل عن الباقين: الشبكة المستقيمة تُصنع هنا من الـ Homography الحقيقية.
القوالب: من assets/templates إذا موجودة، وإلا build_templates بأول 4 خطوط على الجهاز.
الاختبار يقرأ أيضاً بخطوط ما استُعملت للقوالب (مثل ورقة حقيقية مطبوعة بخط مختلف).
"""

import os

import cv2 as cv
import numpy as np

from test_data import (check, run, load, make_puzzle, make_frame, render_letter, render_warped, find_fonts,
                       ALPHABET, CELL, timed)

letters = load("letters")
T = load("types")

FONTS = find_fonts(6)
_templates = None


def templates():
    global _templates
    if _templates is None:
        if os.path.isdir("assets/templates") and os.listdir("assets/templates"):
            _templates = letters.load_templates("assets/templates")
            print("          (templates loaded from assets/templates)")
        else:
            _templates = letters.build_templates(FONTS[:4])
            print(f"          (templates built from {len(FONTS[:4])} fonts)")
    return _templates


def _cell(ch, font, angle=0.0, noise=0.0, blur=0, seed=0):
    g = render_letter(ch, CELL, font)
    if angle:
        M = cv.getRotationMatrix2D((CELL / 2, CELL / 2), angle, 1.0)
        g = cv.warpAffine(g, M, (CELL, CELL), borderValue=255)
    if blur:
        g = cv.GaussianBlur(g, (blur, blur), 0)
    if noise:
        g = np.clip(g + np.random.default_rng(seed).normal(0, noise, g.shape), 0, 255).astype(np.uint8)
    return cv.cvtColor(g, cv.COLOR_GRAY2BGR)


def test_fonts_found():
    check(len(FONTS) >= 4, f"found {len(FONTS)} bold TTF fonts on this computer (need 4 for templates): {[os.path.basename(f) for f in FONTS]}")


def test_templates():
    t = templates()
    check(sorted(t.keys()) == list(ALPHABET), "templates have the 26 letters A..Z")
    check(all(len(v) >= 4 for v in t.values()), "every letter has at least 4 templates (4 fonts)")
    check(all(x.shape == (32, 32) and x.dtype == np.uint8 for v in t.values() for x in v), "every template is (32, 32) uint8")
    a = t["A"][0]
    check(a[a > 127].size > 0.1 * a.size and a[0, 0] < 128, "templates are white ink on black")


def test_normalize_letter():
    img = np.zeros((64, 64), np.uint8)
    img[5:45, 40:50] = 255                             # tall thin blob, not centred
    out = letters.normalize_letter(img)
    ys, xs = np.nonzero(out > 127)
    check(out.shape == (32, 32), "normalize_letter output is (32, 32)")
    check(abs(xs.mean() - 15.5) < 2 and abs(ys.mean() - 15.5) < 2, "the letter is moved to the centre")
    check((ys.max() - ys.min()) > 2.5 * (xs.max() - xs.min()), "the shape is not stretched (tall stays tall)")


def test_extract_letter():
    white = np.full((CELL, CELL, 3), 255, np.uint8)
    check(letters.extract_letter(white) is None, "an empty cell -> None")
    dots = white.copy()
    for x, y in [(20, 20), (40, 45), (30, 12)]:
        cv.circle(dots, (x, y), 1, (0, 0, 0), -1)
    check(letters.extract_letter(dots) is None, "a cell with only tiny dots -> None")
    a = letters.extract_letter(_cell("A", FONTS[0]))
    check(a is not None and a.shape == (32, 32), "a cell with A -> (32, 32) letter image")
    border = _cell("A", FONTS[0])
    border[:, :4] = 0                                   # piece of the grid frame on the edge
    border[:3, :] = 0
    b = letters.extract_letter(border)
    check(b is not None and np.abs(a.astype(int) - b.astype(int)).mean() < 20, "frame pieces on the cell edge are ignored")


def test_count_holes():
    want = {"B": 2, "O": 1, "A": 1, "D": 1, "P": 1, "L": 0, "X": 0, "S": 0}
    got = {ch: letters.count_holes(letters.extract_letter(_cell(ch, FONTS[0]))) for ch in want}
    check(got == want, f"count_holes: {got}")


def _accuracy(fonts, **kw):
    t = templates()
    right = top3 = 0
    total = 0
    confs_ok = True
    for fi, font in enumerate(fonts):
        for i, ch in enumerate(ALPHABET):
            r = letters.read_cell(_cell(ch, font, seed=i + 31 * fi, **kw), t)
            total += 1
            right += r.letter == ch
            top3 += ch in [x[0] for x in r.top3]
            confs_ok &= 0.0 <= r.confidence <= 1.0 and len(r.top3) == 3
    return right / total, top3 / total, confs_ok


def test_read_cell_clean():
    acc, top3, ok = _accuracy(FONTS[:4])
    check(ok, "read_cell gives confidence in [0, 1] and exactly 3 candidates")
    check(acc >= 0.97, f"clean letters, template fonts: accuracy {100 * acc:.0f}% (want >= 97%)")


def test_read_cell_new_fonts():
    other = FONTS[4:] or FONTS[:1]
    acc, top3, _ = _accuracy(other)
    check(acc >= 0.85, f"fonts NOT used for the templates: accuracy {100 * acc:.0f}% (want >= 85%)")
    check(top3 >= 0.95, f"the right letter is in top3 {100 * top3:.0f}% of the time (want >= 95%)")


def test_read_cell_hard():
    for name, kw in {"rotated 5 degrees": dict(angle=5), "noise": dict(noise=25), "blur": dict(blur=5)}.items():
        acc, _, _ = _accuracy(FONTS[:2], **kw)
        check(acc >= 0.85, f"{name}: accuracy {100 * acc:.0f}% (want >= 85%)")


def test_empty_cell():
    r = letters.read_cell(np.full((CELL, CELL, 3), 255, np.uint8), templates())
    check(r.letter == "?" and r.confidence == 0, f"an empty cell -> letter '?' and confidence 0 (got {r.letter!r}, {r.confidence})")


def test_similar_letters():
    t = templates()
    for group in ["OQD", "IL", "UV", "MN", "EF"]:
        res = []
        for font in FONTS:
            for ch in group:
                res.append(letters.read_cell(_cell(ch, font), t).letter == ch)
        check(np.mean(res) >= 0.85, f"similar letters {'/'.join(group)}: {100 * np.mean(res):.0f}% right")


def test_confidence_low_when_unsure():
    t = templates()
    sure = letters.read_cell(_cell("X", FONTS[0]), t).confidence
    smudge = _cell("O", FONTS[0], blur=9, noise=40)
    unsure = letters.read_cell(smudge, t).confidence
    check(unsure < sure, f"a smudged letter has lower confidence ({unsure:.2f}) than a clean one ({sure:.2f})")


def _grid(puzzle, warped):
    return T.Grid(corners=None, H=None, H_inv=None, rows=puzzle["rows"], cols=puzzle["cols"], warped=warped, centers=None)


def _acc(readings, puzzle):
    got = letters.letters_of(readings)
    return np.mean([a == b for ra, rb in zip(got, puzzle["letters"]) for a, b in zip(ra, rb)])


def test_read_grid_perfect():
    puzzle = make_puzzle(12, 12, seed=2)
    readings = letters.read_grid(_grid(puzzle, render_warped(puzzle["letters"], CELL, FONTS[-1])), templates())
    check(len(readings) == 12 and all(len(r) == 12 for r in readings), "read_grid returns rows x cols readings")
    acc = _acc(readings, puzzle)
    check(acc >= 0.90, f"read_grid on a perfect straight grid (a font not in the templates): {100 * acc:.0f}% (want >= 90%)")


def test_read_grid_from_camera():
    """الشبكة من صورة كاميرا صناعية مائلة (بالـ Homography الحقيقية، بدون P2)."""
    puzzle = make_puzzle(12, 14, seed=6)
    for angle, tilt, scale in [(15, 0.15, 0.85), (-30, 0.25, 0.7), (5, 0.0, 0.55)]:
        frame, truth = make_frame(puzzle, angle=angle, tilt=tilt, scale=scale)
        warped = cv.warpPerspective(frame, truth["H"], (14 * CELL, 12 * CELL))
        acc = _acc(letters.read_grid(_grid(puzzle, warped), templates()), puzzle)
        check(acc >= 0.95, f"camera frame (angle {angle}, tilt {tilt}, scale {scale}): {100 * acc:.0f}% right (want >= 95%)")


def test_confusion_matrix():
    true = list("OOOOQQQQILIL")
    pred = list("OOOQQQOQILLL")
    matrix, acc, pairs = letters.confusion_matrix(true, pred)
    check(np.asarray(matrix).shape == (26, 26) and np.asarray(matrix).sum() == 12, "matrix is 26 x 26 and counts all the cells")
    check(abs(acc - 9 / 12) < 1e-6, f"accuracy is 9 / 12 (got {acc})")
    check(len(pairs) > 0 and pairs[0][0] in [("O", "Q"), ("Q", "O"), ("I", "L")], f"most confused pairs: {pairs[:3]}")


def test_speed():
    puzzle = make_puzzle(12, 12, seed=2)
    g = _grid(puzzle, render_warped(puzzle["letters"], CELL, FONTS[0]))
    _, ms = timed(letters.read_grid, g, templates(), repeat=2)
    check(ms < 500, f"read_grid on 12 x 12 takes {ms:.0f} ms (want < 500 ms: it runs only in READ, not every frame)")


if __name__ == "__main__":
    run([test_fonts_found, test_templates, test_normalize_letter, test_extract_letter, test_count_holes,
         test_read_cell_clean, test_read_cell_new_fonts, test_read_cell_hard, test_empty_cell, test_similar_letters,
         test_confidence_low_when_unsure, test_read_grid_perfect, test_read_grid_from_camera, test_confusion_matrix, test_speed])
