"""
اختبارات P4: التتبع والثبات وكشف اليد (T4).
التشغيل (من مجلد project):  python tests/test_p4_tracking.py
Tracker وOcclusionDetector وLetterVoter مستقلة: الزوايا والـ Homography الحقيقية من test_data.
آخر اختبار (StateMachine) يحتاج شغل P1 وP2 وP3، فإذا ناقص شي بيقول "skipped".
"""

import cv2 as cv
import numpy as np

from test_data import (check, run, load, make_puzzle, make_frame, make_video, add_hand, empty_desk,
                       find_fonts, CELL, timed)

tracking = load("tracking")
T = load("types")


def _gray(frame):
    return cv.cvtColor(frame, cv.COLOR_BGR2GRAY)


def test_sharpness():
    frame, _ = make_frame(make_puzzle(12, 12, seed=1))
    sharp = tracking.sharpness(_gray(frame))
    blurred = tracking.sharpness(_gray(make_frame(make_puzzle(12, 12, seed=1), blur=15)[0]))
    check(sharp > 2 * blurred, f"sharpness: clean {sharp:.0f} > 2 x motion-blurred {blurred:.0f}")


def test_is_still():
    base = np.float32([[100, 100], [500, 110], [510, 500], [90, 490]])
    rng = np.random.default_rng(0)
    still = [base + rng.normal(0, 0.3, base.shape) for _ in range(6)]
    moving = [base + i * 3 for i in range(6)]
    check(tracking.is_still(still) is True, "corners shaking less than 1 px for 6 frames -> still")
    check(tracking.is_still(moving) is False, "corners moving 3 px every frame -> not still")
    check(tracking.is_still(still[:3]) is False, "only 3 frames of history (need 5) -> not still yet")


def test_letter_voter():
    def frame_readings(letter, conf):
        return [[T.CellReading(letter, conf, [(letter, conf), ("?", 0), ("?", 0)]) for _ in range(2)] for _ in range(2)]
    voter = tracking.LetterVoter(2, 2, needed=5)
    for letter, conf in [("O", 0.8), ("Q", 0.9), ("O", 0.8), ("O", 0.7)]:
        voter.add(frame_readings(letter, conf))
    check(not voter.ready(), "voter is not ready after 4 frames (needs 5)")
    voter.add(frame_readings("Q", 0.9))
    check(voter.ready(), "voter is ready after 5 frames")
    res = voter.result()
    check(len(res) == 2 and len(res[0]) == 2 and res[0][0].letter == "O", f"O (3 votes) wins over Q (2 votes): got {res[0][0].letter}")
    check(0 < res[0][0].confidence <= 1, "the result has a confidence in (0, 1]")


def _track(frames, truths, start_index=0):
    tracker = tracking.Tracker()
    tracker.start(_gray(frames[start_index]), truths[start_index]["corners"])
    errors, oks, times = [], [], []
    import time
    for frame, truth in zip(frames[start_index + 1:], truths[start_index + 1:]):
        t0 = time.perf_counter()
        ok, corners, info = tracker.update(_gray(frame))
        times.append(1000 * (time.perf_counter() - t0))
        oks.append(ok)
        errors.append(float(np.linalg.norm(np.float32(corners) - truth["corners"], axis=1).max()))
    return np.array(oks), np.array(errors), np.array(times)


def test_tracker_static():
    frames, truths = make_video(make_puzzle(12, 12, seed=1), n=1, still=15)
    oks, errors, _ = _track(frames, truths)
    check(oks.all(), "static paper: tracking ok in every frame")
    check(errors.max() < 1.5, f"static paper: corners do not drift (max error {errors.max():.2f} px)")


def test_tracker_moving():
    frames, truths = make_video(make_puzzle(12, 12, seed=1), n=40)
    oks, errors, times = _track(frames, truths)
    check(oks.mean() > 0.95, f"moving and turning paper: ok in {100 * oks.mean():.0f}% of the frames")
    check(np.median(errors) < 3 and errors.max() < 6, f"corner error: median {np.median(errors):.2f} px, max {errors.max():.2f} px")
    check(np.median(times) < 15, f"update takes {np.median(times):.1f} ms per frame (want < 15 ms)")


def test_tracker_hand():
    puzzle = make_puzzle(12, 12, seed=1)
    frames, truths = make_video(puzzle, n=30)
    covered = [add_hand(f, t["centers"][3, 9], axes=(60, 100)) if i > 5 else f for i, (f, t) in enumerate(zip(frames, truths))]
    oks, errors, _ = _track(covered, truths)
    check(oks.mean() > 0.9 and np.median(errors) < 4, f"a hand on part of the grid: tracking continues (ok {100 * oks.mean():.0f}%, error {np.median(errors):.2f} px)")


def test_tracker_lost():
    frames, truths = make_video(make_puzzle(12, 12, seed=1), n=1, still=5)
    tracker = tracking.Tracker()
    tracker.start(_gray(frames[0]), truths[0]["corners"])
    for f in frames[1:]:
        tracker.update(_gray(f))
    results = [tracker.update(_gray(empty_desk()))[0] for _ in range(3)]
    check(not all(results), "the paper is gone (empty desk): update returns ok = False")


def _warped_gray(frame, truth):
    return cv.cvtColor(cv.warpPerspective(frame, truth["H"], (truth["cols"] * CELL, truth["rows"] * CELL)), cv.COLOR_BGR2GRAY)


def test_occlusion():
    puzzle = make_puzzle(12, 12, seed=1)
    frame, truth = make_frame(puzzle, angle=10)
    det = tracking.OcclusionDetector()
    det.set_reference(_warped_gray(frame, truth), 12, 12)
    hand = add_hand(frame, truth["centers"][7, 4], axes=(55, 85))
    changed = np.any(hand != frame, axis=2).astype(np.uint8) * 255
    cover = cv.warpPerspective(changed, truth["H"], (12 * CELL, 12 * CELL)).reshape(12, CELL, 12, CELL).mean(axis=(1, 3)) / 255
    want = cover > 0.5
    first, _ = det.update(_warped_gray(hand, truth))
    check(not np.asarray(first).any(), "first frame with the hand: wait before deciding (no cell marked yet)")
    for _ in range(3):
        occ, paper_changed = det.update(_warped_gray(hand, truth))
    occ = np.asarray(occ, bool)
    iou = (occ & want).sum() / max((occ | want).sum(), 1)
    check(occ.shape == (12, 12), "occluded has shape (rows, cols)")
    check(iou > 0.6, f"the covered cells are found: {occ.sum()} marked, {want.sum()} really covered (IoU {iou:.2f})")
    check(not paper_changed, f"a hand on {100 * want.mean():.0f}% of the cells is NOT a new paper")
    occ2, _ = det.update(_warped_gray(frame, truth))
    for _ in range(2):
        occ2, _ = det.update(_warped_gray(frame, truth))
    check(not np.asarray(occ2).any(), "when the hand goes away, the cells are not covered any more")


def test_paper_changed():
    frame, truth = make_frame(make_puzzle(12, 12, seed=1), angle=10)
    other, truth2 = make_frame(make_puzzle(12, 12, seed=99), angle=10)
    det = tracking.OcclusionDetector()
    det.set_reference(_warped_gray(frame, truth), 12, 12)
    flags = [det.update(_warped_gray(other, truth2))[1] for _ in range(8)]
    check(flags[-1] and not flags[0], f"another paper with other letters: paper_changed becomes True after a few frames ({flags.index(True) + 1 if True in flags else '-'})")


def _have_all():
    try:
        p1, p2, p3 = load("search"), load("grid"), load("letters")
        frame, _ = make_frame(make_puzzle(10, 10, seed=1))
        p2.detect_grid(frame)
        p3.read_cell(np.full((CELL, CELL, 3), 255, np.uint8), {"A": [np.zeros((32, 32), np.uint8)]})
        p1.search_words([[T.CellReading("A", 1, [("A", 1)] * 3)]], ["A"])
        return True
    except NotImplementedError:
        return False


def test_state_machine():
    if not _have_all():
        print("          skipped: needs detect_grid (P2), read_cell (P3) and search_words (P1) first")
        return
    letters = load("letters")
    templates = letters.build_templates(find_fonts(4))
    puzzle = make_puzzle(12, 12, seed=1)
    words = puzzle["words"] + [puzzle["missing"]]
    machine = tracking.StateMachine(templates, words)
    frames, _ = make_video(puzzle, n=30, still=12)
    states = []
    for f in frames:
        out = machine.step(f)
        states.append(out["state"])
    check(states[0] in (T.State.SEARCH, T.State.LOCK), f"first state is SEARCH or LOCK ({states[0]})")
    check(states[-1] == T.State.TRACK, f"after the paper is still, the machine reaches TRACK (last: {states[-1]})")
    found = sorted(r.word for r in out["results"] if r.found)
    check(found == sorted(puzzle["words"]), f"words found: {found}")
    check(machine.detection_ratio() <= 0.2 or len(frames) < 10, f"full detection in {100 * machine.detection_ratio():.0f}% of the frames (want <= 20%)")
    for _ in range(4):
        out = machine.step(empty_desk())
    check(out["state"] in (T.State.LOST, T.State.SEARCH), f"paper gone -> LOST then SEARCH (got {out['state']})")
    machine.reset()
    check(machine.step(empty_desk())["state"] == T.State.SEARCH, "reset() goes back to SEARCH")


if __name__ == "__main__":
    run([test_sharpness, test_is_still, test_letter_voter, test_tracker_static, test_tracker_moving, test_tracker_hand,
         test_tracker_lost, test_occlusion, test_paper_changed, test_state_machine])
