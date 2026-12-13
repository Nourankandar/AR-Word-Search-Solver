"""
اختبارات P2: كشف الشبكة (T2).
التشغيل (من مجلد project):  python tests/test_p2_grid.py
مستقل عن الباقين: إذا downscale وto_binary (P1) لسا ما انكتبوا، بيستعمل البديل الوهمي لحاله.
"""

import cv2 as cv
import numpy as np

from test_data import (check, run, load, make_puzzle, make_frame, text_page, empty_desk, add_hand,
                       match_corners_error, timed, CELL)

grid = load("grid")

POSES = [  # (rows, cols, angle, tilt, scale)
    (12, 12, 0, 0.0, 0.80),
    (12, 12, 25, 0.18, 0.85),
    (10, 14, 120, 0.25, 0.60),
    (8, 8, -40, 0.10, 0.50),
    (16, 16, 10, 0.20, 0.90),
    (16, 12, 200, 0.0, 0.70),
]


def _binary(frame):
    """binary مستقل عن P1، حتى نختبر find_candidates لحاله."""
    small = cv.resize(frame, (640, 360), interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    binary = cv.adaptiveThreshold(cv.GaussianBlur(gray, (5, 5), 0), 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 25, 10)
    return gray, binary


def _shoelace(q):
    q = np.asarray(q, float)
    return float(sum(q[i, 0] * q[(i + 1) % 4, 1] - q[(i + 1) % 4, 0] * q[i, 1] for i in range(4)))


def test_order_corners():
    square = np.float32([[100, 100], [300, 100], [300, 300], [100, 300]])
    shuffled = square[[2, 0, 3, 1]]
    out = np.asarray(grid.order_corners(shuffled), np.float32).reshape(4, 2)
    check(np.allclose(out, square), "order_corners: top-left, top-right, bottom-right, bottom-left")
    a = np.deg2rad(30)
    rot = (square - 200) @ np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T + 200
    out = np.asarray(grid.order_corners(rot[[3, 1, 0, 2]]), np.float32).reshape(4, 2)
    check(np.argmin(out.sum(1)) == 0 and _shoelace(out) > 0, "rotated quad: starts at the smallest x + y and goes clockwise")
    check(out.dtype == np.float32 and out.shape == (4, 2), "output is (4, 2) float32")


def test_neighbors():
    check(sorted(grid.neighbors(0, 0, 10, 12)) == [(0, 1), (1, 0), (1, 1)], "corner cell has 3 neighbours")
    check(len(grid.neighbors(0, 5, 10, 12)) == 5, "edge cell has 5 neighbours")
    check(len(grid.neighbors(4, 5, 10, 12)) == 8 and (4, 5) not in grid.neighbors(4, 5, 10, 12), "middle cell has 8 neighbours (not itself)")
    check(len(grid.neighbors(9, 11, 10, 12)) == 3, "last cell (9, 11) has 3 neighbours")


def test_find_candidates():
    frame, truth = make_frame(make_puzzle(12, 12, seed=1), angle=20, tilt=0.15)
    gray, binary = _binary(frame)
    candidates = grid.find_candidates(binary)
    check(len(candidates) >= 1, f"find_candidates returns {len(candidates)} quads")
    check(all(np.asarray(q).reshape(-1, 2).shape == (4, 2) for q in candidates), "every candidate has 4 corners")
    errors = [match_corners_error(np.asarray(q, np.float32).reshape(4, 2), truth["corners"] / 2) for q in candidates]
    check(min(errors) < 4, f"one candidate is the inner edge of the grid frame (error {min(errors):.1f} px at 640 wide). RETR_TREE needed")
    check(len(candidates) <= 8, f"only a few big candidates are kept ({len(candidates)})")


def test_choose_grid():
    frame, truth = make_frame(make_puzzle(12, 12, seed=1), angle=20, tilt=0.15)
    gray, binary = _binary(frame)
    best = grid.choose_grid(gray, grid.find_candidates(binary))
    ok = best is not None and match_corners_error(np.asarray(best, np.float32).reshape(4, 2), truth["corners"] / 2) < 4
    check(ok, "choose_grid picks the grid, not the paper edge (the paper is bigger)")
    gray2, binary2 = _binary(text_page())
    check(grid.choose_grid(gray2, grid.find_candidates(binary2)) is None, "choose_grid returns None for a page of text in a frame")


def test_count_rows_cols():
    for rows, cols in [(8, 8), (10, 14), (16, 16)]:
        frame, truth = make_frame(make_puzzle(rows, cols, seed=rows), angle=10)
        dst = np.float32([[0, 0], [800, 0], [800, 800], [0, 800]])
        warped = cv.warpPerspective(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), cv.getPerspectiveTransform(truth["corners"], dst), (800, 800))
        _, b = cv.threshold(warped, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
        got = grid.count_rows_cols(b)
        check(got is not None and tuple(got) == (rows, cols), f"count_rows_cols on a {rows} x {cols} grid gives {got}")


def _centers_error(found, truth):
    f = np.asarray(found, np.float32).reshape(-1, 2)
    t = truth.reshape(-1, 2)
    return float(np.linalg.norm(f[:, None] - t[None], axis=2).min(1).max())


def test_detect_grid_poses():
    for rows, cols, angle, tilt, scale in POSES:
        frame, truth = make_frame(make_puzzle(rows, cols, seed=rows + cols), angle=angle, tilt=tilt, scale=scale)
        g = grid.detect_grid(frame)
        name = f"{rows} x {cols}, angle {angle}, tilt {tilt}, scale {scale}"
        if g is None:
            check(False, f"{name}: no grid found")
            continue
        err = match_corners_error(g.corners, truth["corners"])
        size_ok = {g.rows, g.cols} == {rows, cols}
        warp_ok = g.warped.shape == (g.rows * CELL, g.cols * CELL, 3)
        cerr = _centers_error(g.centers, truth["centers"])
        check(size_ok and err < 6 and warp_ok and cerr < 8,
              f"{name}: found {g.rows} x {g.cols}, corner error {err:.1f} px, cell center error {cerr:.1f} px")
    g = grid.detect_grid(make_frame(make_puzzle(12, 12, seed=1), angle=25)[0])
    check(np.allclose(g.H @ g.H_inv, np.eye(3), atol=1e-6), "H_inv is the inverse of H")
    p = cv.perspectiveTransform(g.corners.reshape(-1, 1, 2).astype(np.float32), g.H).reshape(4, 2)
    want = np.float32([[0, 0], [g.cols * CELL, 0], [g.cols * CELL, g.rows * CELL], [0, g.rows * CELL]])
    check(np.abs(p - want).max() < 1, "H sends the 4 corners to the corners of the straight grid")


def test_detect_grid_hard():
    puzzle = make_puzzle(12, 12, seed=4)
    cases = {
        "shadow": dict(shadow=True, light=0.85, angle=12),
        "noise": dict(noise=10, angle=-15),
        "motion blur": dict(blur=5, angle=5),
        "far away (small)": dict(scale=0.55, angle=30),
        "dark": dict(light=0.45, angle=-8),
    }
    for name, kw in cases.items():
        frame, truth = make_frame(puzzle, **kw)
        g = grid.detect_grid(frame)
        ok = g is not None and match_corners_error(g.corners, truth["corners"]) < 8 and {g.rows, g.cols} == {12}
        check(ok, f"hard case '{name}': grid found and corners correct")
    frame, truth = make_frame(puzzle, angle=10)
    hand = add_hand(frame, truth["centers"][11, 2] + np.float32([-40, 230]), axes=(60, 90))
    g = grid.detect_grid(hand)
    check(g is not None, "a hand on the bottom of the paper (not on the grid): grid still found")


def test_reject():
    check(grid.detect_grid(text_page()) is None, "a page of text in a frame -> None")
    check(grid.detect_grid(empty_desk()) is None, "an empty desk -> None")


def test_cell_centers():
    frame, truth = make_frame(make_puzzle(10, 14, seed=2), angle=15, tilt=0.2)
    centers = grid.cell_centers(10, 14, truth["H_inv"])
    check(centers.shape == (10, 14, 2), "cell_centers shape is (rows, cols, 2)")
    check(np.abs(centers - truth["centers"]).max() < 0.5, "cell_centers match the true centers (x, y)")


def test_make_warp():
    puzzle = make_puzzle(10, 14, seed=2)
    frame, truth = make_frame(puzzle, angle=15, tilt=0.2)
    warped, H, H_inv = grid.make_warp(frame, truth["corners"], 10, 14)
    check(warped.shape == (10 * CELL, 14 * CELL, 3), f"make_warp shape is (rows * 64, cols * 64, 3): {warped.shape}")
    check(np.allclose(H, truth["H"], atol=1e-6) or np.allclose(H / H[2, 2], truth["H"] / truth["H"][2, 2], atol=1e-4), "H is the true homography")


def test_rotate_grid():
    frame, truth = make_frame(make_puzzle(10, 14, seed=2), angle=10)
    g = grid.detect_grid(frame)
    if g is None:
        check(False, "detect_grid needed first")
        return
    g1 = grid.rotate_grid(g, 1, frame)
    check((g1.rows, g1.cols) == (g.cols, g.rows), "rotate_grid k=1 swaps rows and cols")
    check(np.allclose(g1.corners, np.roll(g.corners, -1, axis=0)) or np.allclose(g1.corners, np.roll(g.corners, 1, axis=0)),
          "rotate_grid k=1 rolls the corners by one")
    diffs = [np.abs(g1.warped.astype(int) - np.rot90(g.warped, k).astype(int)).mean() for k in (1, -1)]
    check(min(diffs) < 25, f"the new warped is the old one turned 90 degrees (difference {min(diffs):.1f})")
    g4 = grid.rotate_grid(g, 4 % 4, frame)
    check(np.allclose(g4.corners, g.corners), "rotate_grid k=0 keeps the grid")


def test_speed():
    frame, _ = make_frame(make_puzzle(12, 12, seed=1), angle=20, tilt=0.1)
    _, ms = timed(grid.detect_grid, frame)
    check(ms < 40, f"detect_grid takes {ms:.1f} ms per frame (want < 40 ms)")


if __name__ == "__main__":
    run([test_order_corners, test_neighbors, test_find_candidates, test_choose_grid, test_count_rows_cols,
         test_detect_grid_poses, test_detect_grid_hard, test_reject, test_cell_centers, test_make_warp,
         test_rotate_grid, test_speed])
