"""
اختبار الدمج (للكل، بأيام 9 إلى 11): يشغّل التطبيق كامل على فيديو صناعي، من الصورة للرسم.
التشغيل (من مجلد project):  python tests/test_integration.py
يحتاج شغل الخمسة. يحفظ test_output/integration_*.png وtest_output/integration.avi لتشوفوها.
"""

import os
import time

import cv2 as cv
import numpy as np

from test_data import (check, run, load, make_puzzle, make_frame, make_video, add_hand, empty_desk, text_page,
                       find_fonts, match_corners_error)

T = load("types")
grid_mod, letters, search, tracking, overlay = (load(m) for m in ["grid", "letters", "search", "tracking", "overlay"])

os.makedirs("test_output", exist_ok=True)
_templates = None


def templates():
    global _templates
    if _templates is None:
        if os.path.isdir("assets/templates") and os.listdir("assets/templates"):
            _templates = letters.load_templates("assets/templates")
        else:
            _templates = letters.build_templates(find_fonts(4))
    return _templates


def _solve(frame, words):
    g = grid_mod.detect_grid(frame)
    if g is None:
        return None, None, None
    return search.choose_orientation(g, frame, templates(), words)


def test_one_frame_many_poses():
    """صورة واحدة بكل وضع: كشف ثم قراءة ثم اتجاه ثم بحث ثم رسم."""
    cases = [(12, 12, 0, 0.0, 0.8), (12, 12, 35, 0.2, 0.8), (10, 14, 100, 0.15, 0.65), (16, 16, 190, 0.1, 0.9), (8, 8, -60, 0.25, 0.55)]
    for i, (rows, cols, angle, tilt, scale) in enumerate(cases):
        puzzle = make_puzzle(rows, cols, seed=10 + i)
        words = puzzle["words"] + [puzzle["missing"]]
        frame, truth = make_frame(puzzle, angle=angle, tilt=tilt, scale=scale)
        g, readings, results = _solve(frame, words)
        name = f"{rows} x {cols}, angle {angle}"
        if g is None:
            check(False, f"{name}: no grid")
            continue
        found = sorted(r.word for r in results if r.found)
        ok = found == sorted(puzzle["words"]) and not any(r.found for r in results if r.word == puzzle["missing"])
        check(ok, f"{name}: found {len(found)} / {len(puzzle['words'])} words, the missing word not found")
        colors = overlay.word_colors(len(results))
        canvas, mask = overlay.draw_lines(results, g.rows, g.cols, colors)
        out = overlay.project_overlay(frame, canvas, mask, g.H_inv)
        out = overlay.draw_status_bar(out, results, colors, T.State.TRACK, 0.0)
        cv.imwrite(f"test_output/integration_{i}.png", out)
        err = match_corners_error(g.corners, truth["corners"])
        check(err < 6, f"{name}: reprojection error at the grid corners {err:.1f} px")


def test_no_grid():
    for name, frame in [("empty desk", empty_desk()), ("page of text", text_page())]:
        check(grid_mod.detect_grid(frame) is None, f"{name}: 'no grid' (nothing drawn)")


def test_live_video():
    """فيديو: ثابت 12 صورة، ثم حركة 40 صورة مع يد بالنص، ثم الورقة تختفي."""
    puzzle = make_puzzle(12, 12, seed=1)
    words = puzzle["words"] + [puzzle["missing"]]
    frames, truths = make_video(puzzle, n=40, still=12)
    frames = [add_hand(f, t["centers"][4, 9], axes=(55, 90)) if 25 <= i < 40 else f for i, (f, t) in enumerate(zip(frames, truths))]
    frames += [empty_desk()] * 5
    machine = tracking.StateMachine(templates(), words)
    smoother = overlay.PoseSmoother()
    writer = cv.VideoWriter("test_output/integration.avi", cv.VideoWriter_fourcc(*"MJPG"), 15, (1280, 720))
    track_times, states = [], []
    for i, frame in enumerate(frames):
        t0 = time.perf_counter()
        out = machine.step(frame)
        shown = frame
        g = out["grid"]
        if out["state"] == T.State.TRACK and g is not None:
            corners = smoother.smooth(g.corners)
            dst = np.float32([[0, 0], [g.cols * 64, 0], [g.cols * 64, g.rows * 64], [0, g.rows * 64]])
            H_inv = cv.getPerspectiveTransform(dst, np.float32(corners))
            colors = overlay.word_colors(len(out["results"]))
            canvas, mask = overlay.draw_lines(out["results"], g.rows, g.cols, colors, out["occluded"])
            shown = overlay.project_overlay(frame, canvas, mask, H_inv)
        dt = 1000 * (time.perf_counter() - t0)
        if out["state"] == T.State.TRACK and not out["full_detection"]:
            track_times.append(dt)
        states.append(out["state"])
        writer.write(shown)
    writer.release()
    check(T.State.TRACK in states[:20], "the machine reaches TRACK while the paper is still")
    tracked = sum(s == T.State.TRACK for s in states[12:52])
    check(tracked >= 35, f"TRACK kept during the move and the hand: {tracked} / 40 frames")
    check(states[-1] in (T.State.SEARCH, T.State.LOST), f"paper gone -> {states[-1]}")
    fps = 1000 / np.median(track_times) if track_times else 0
    check(fps >= 15, f"median speed in TRACK (tracking + drawing): {fps:.0f} FPS (want >= 15 on this computer)")
    check(machine.detection_ratio() <= 0.2, f"full detection in {100 * machine.detection_ratio():.0f}% of the frames (want <= 20%)")
    print("          saved test_output/integration.avi: open it and look")


if __name__ == "__main__":
    run([test_one_frame_many_poses, test_no_grid, test_live_video])
