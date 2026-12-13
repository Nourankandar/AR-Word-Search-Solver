"""
اختبارات P5: الرسم والإسقاط وشريط الحالة (T5).
التشغيل (من مجلد project):  python tests/test_p5_overlay.py
مستقل عن الباقين: النتائج (WordResult) والـ Homography الحقيقية من test_data.
يحفظ صورة النتيجة في test_output/p5_overlay.png لتشوفها بعينك.
"""

import os

import cv2 as cv
import numpy as np

from test_data import check, run, load, make_puzzle, make_frame, CELL, timed

overlay = load("overlay")
T = load("types")


def _results(puzzle, uncertain_word=None, missing=True):
    out = []
    for w in puzzle["words"]:
        cells = puzzle["answers"][w][0]
        dr = int(np.sign(cells[1][0] - cells[0][0]))
        dc = int(np.sign(cells[1][1] - cells[0][1]))
        out.append(T.WordResult(word=w, found=True, uncertain=(w == uncertain_word), start=cells[0], direction=(dr, dc), cells=cells))
    if missing:
        out.append(T.WordResult(word=puzzle["missing"], found=False))
    return out


def _center(r, c):
    return int((c + 0.5) * CELL), int((r + 0.5) * CELL)


def test_word_colors():
    colors = overlay.word_colors(10)
    check(len(colors) == 10 and all(len(c) == 3 and all(0 <= int(v) <= 255 for v in c) for c in colors), "word_colors(10) gives 10 BGR colors")
    arr = np.array(colors, float)
    gaps = np.linalg.norm(arr[:, None] - arr[None], axis=2) + 1e9 * np.eye(10)
    check(gaps.min() > 40, f"the colors are easy to tell apart (closest pair distance {gaps.min():.0f})")


def test_draw_lines():
    puzzle = make_puzzle(12, 12, seed=3)
    results = _results(puzzle)
    canvas, mask = overlay.draw_lines(results, 12, 12, overlay.word_colors(len(results)))
    check(canvas.shape == (12 * CELL, 12 * CELL, 3) and mask.shape == (12 * CELL, 12 * CELL), "canvas and mask have the size of the straight grid")
    on = all(mask[_center(r, c)[1], _center(r, c)[0]] > 0 for res in results if res.found for r, c in res.cells)
    check(on, "the mask covers the centre of every cell of every found word")
    used = {cell for res in results if res.found for cell in res.cells}
    far = [(r, c) for r in range(12) for c in range(12)
           if all(abs(r - a) > 1 or abs(c - b) > 1 for a, b in used)]
    if far:
        check(all(mask[_center(r, c)[1], _center(r, c)[0]] == 0 for r, c in far), f"cells far from every word stay empty ({len(far)} cells)")
    _, m2 = overlay.draw_lines([T.WordResult(word="ZEBRA", found=False)], 12, 12, overlay.word_colors(1))
    check(m2.max() == 0, "a word that was not found draws nothing")
    res = results[0]
    width = 0
    r, c = res.cells[len(res.cells) // 2]
    x, y = _center(r, c)
    dr, dc = res.direction
    perp = np.array([-dr, dc], float)                  # the line goes (dc, dr) in (x, y), so (-dr, dc) is perpendicular
    perp = perp / np.linalg.norm(perp)
    for t in range(0, CELL):
        px, py = int(round(x + perp[0] * t)), int(round(y + perp[1] * t))
        if 0 <= px < mask.shape[1] and 0 <= py < mask.shape[0] and mask[py, px] > 0:
            width = t
        else:
            break
    check(0.4 * CELL <= 2 * width <= 0.8 * CELL, f"the line is thick: about {2 * width} px for a {CELL} px cell (about 60%)")


def test_occluded_cells():
    puzzle = make_puzzle(12, 12, seed=3)
    results = _results(puzzle, missing=False)
    res = results[1]
    hidden = res.cells[len(res.cells) // 2]
    occ = np.zeros((12, 12), bool)
    occ[hidden] = True
    _, mask = overlay.draw_lines(results, 12, 12, overlay.word_colors(len(results)), occluded=occ)
    x, y = _center(*hidden)
    others = [cell for cell in res.cells if cell != hidden]
    check(mask[y, x] == 0, f"no line on the covered cell {hidden}")
    check(all(mask[_center(*cell)[1], _center(*cell)[0]] > 0 for cell in others if not occ[cell]), "the other cells of the word still have the line")


def test_uncertain_looks_different():
    puzzle = make_puzzle(12, 12, seed=3)
    w = puzzle["words"][1]
    sure = _results(puzzle, missing=False)
    unsure = _results(puzzle, uncertain_word=w, missing=False)
    colors = overlay.word_colors(len(sure))
    c1, m1 = overlay.draw_lines(sure, 12, 12, colors)
    c2, m2 = overlay.draw_lines(unsure, 12, 12, colors)
    check(not (np.array_equal(m1, m2) and np.array_equal(c1, c2)), "an uncertain word is drawn differently")


def test_pose_smoother():
    base = np.float32([[300, 200], [900, 210], [920, 600], [280, 590]])
    rng = np.random.default_rng(0)
    smoother = overlay.PoseSmoother()
    noisy = [base + rng.normal(0, 1.5, base.shape).astype(np.float32) for _ in range(30)]
    out = [smoother.smooth(c) for c in noisy]
    shake_in = np.std([n - base for n in noisy[10:]])
    shake_out = np.std([o - base for o in out[10:]])
    check(shake_out < 0.8 * shake_in, f"small shaking is reduced: {shake_in:.2f} px -> {shake_out:.2f} px")
    jump = base + 60
    got = smoother.smooth(jump)
    check(np.abs(got - jump).max() < 1, "a big move (60 px) is followed at once (no delay)")
    smoother.reset()
    check(np.allclose(smoother.smooth(base), base), "after reset() the first corners are taken as they are")


def test_project_overlay():
    puzzle = make_puzzle(12, 12, seed=3)
    frame, truth = make_frame(puzzle, angle=20, tilt=0.15)
    results = _results(puzzle)
    colors = overlay.word_colors(len(results))
    canvas, mask = overlay.draw_lines(results, 12, 12, colors)
    out = overlay.project_overlay(frame, canvas, mask, truth["H_inv"])
    check(out.shape == frame.shape and out.dtype == np.uint8, "project_overlay returns an image with the size of the frame")
    hits = []
    for res, col in zip(results, colors):
        if not res.found:
            continue
        for r, c in res.cells:
            x, y = np.round(truth["centers"][r, c]).astype(int)
            hits.append(np.abs(out[y, x].astype(int) - frame[y, x].astype(int)).sum() > 30)
    check(np.mean(hits) > 0.95, f"the lines fall on the letters of the words in the camera image ({100 * np.mean(hits):.0f}% of the cells)")
    check(np.array_equal(out[:40, :40], frame[:40, :40]), "far from the lines the image is not changed")
    res, col = results[0], np.array(colors[0], float)
    r, c = res.cells[0]
    x, y = np.round(truth["centers"][r, c] + 0).astype(int)
    ys, xs = np.nonzero(cv.warpPerspective(mask, truth["H_inv"], (frame.shape[1], frame.shape[0])) > 200)
    pick = np.argmin((xs - x) ** 2 + (ys - y) ** 2)
    px, py = xs[pick], ys[pick]
    a = (out[py, px].astype(float) - frame[py, px]) / (col - frame[py, px] + 1e-6)
    alpha = float(np.median(a[np.abs(col - frame[py, px]) > 30])) if np.any(np.abs(col - frame[py, px]) > 30) else 0.45
    check(0.3 < alpha < 0.6, f"the line is semi-transparent (alpha about {alpha:.2f}, want about 0.45)")
    os.makedirs("test_output", exist_ok=True)
    cv.imwrite("test_output/p5_overlay.png", out)
    print("          saved test_output/p5_overlay.png: open it and look")


def test_status_bar():
    puzzle = make_puzzle(12, 12, seed=3)
    frame, _ = make_frame(puzzle)
    results = _results(puzzle)
    out = overlay.draw_status_bar(frame, results, overlay.word_colors(len(results)), T.State.TRACK, 24.0)
    check(out.shape == frame.shape, "draw_status_bar keeps the size")
    check(np.array_equal(out[:300], frame[:300]), "the top of the image is not changed")
    check(np.any(out[-30:] != frame[-30:]), "the bar is drawn at the bottom")
    os.makedirs("test_output", exist_ok=True)
    cv.imwrite("test_output/p5_status_bar.png", out[-120:])


def test_reprojection_error():
    a = np.float32([[0, 0], [10, 0], [10, 10], [0, 10]])
    check(abs(overlay.reprojection_error(a + np.float32([3, 4]), a) - 5.0) < 1e-6, "reprojection_error: a shift of (3, 4) gives 5 px")


def test_draw_debug():
    frame, _ = make_frame(make_puzzle(12, 12, seed=3))
    out = overlay.draw_debug(frame, None, None)
    check(out.shape == frame.shape, "draw_debug works even with no grid (returns an image of the same size)")


def test_speed():
    puzzle = make_puzzle(12, 12, seed=3)
    frame, truth = make_frame(puzzle, angle=20, tilt=0.15)
    results = _results(puzzle)
    colors = overlay.word_colors(len(results))
    canvas, mask = overlay.draw_lines(results, 12, 12, colors)
    _, ms = timed(overlay.project_overlay, frame, canvas, mask, truth["H_inv"])
    check(ms < 20, f"project_overlay takes {ms:.1f} ms per frame (want < 20 ms)")


if __name__ == "__main__":
    run([test_word_colors, test_draw_lines, test_occluded_cells, test_uncertain_looks_different, test_pose_smoother,
         test_project_overlay, test_status_bar, test_reprojection_error, test_draw_debug, test_speed])
