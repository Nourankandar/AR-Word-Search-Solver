"""
اختبارات P1: الفيديو والتنضيف (T1) + البحث عن الكلمات (T3 بحث).
التشغيل (من مجلد project):  python tests/test_p1_video_search.py
ما يحتاج كاميرا ولا شغل الباقين: كل البيانات صناعية من test_data.py.
"""

import os
import tempfile

import cv2 as cv
import numpy as np

from test_data import (check, run, load, make_puzzle, make_frame, readings_from_letters, timed)

video = load("video")
pre = load("preprocess")
search = load("search")
T = load("types")


# ------------------------------------------------------------------ T1: الفيديو

def test_parse_args():
    args = video.parse_args(["--source", "0", "--words", "w.txt", "--mirror"])
    check(args.source == "0" and args.words == "w.txt", "parse_args reads --source and --words")
    check(args.mirror is True and args.debug is False, "parse_args: --mirror is True, --debug is False by default")


def test_video_source_folder():
    folder = tempfile.mkdtemp()
    frame, _ = make_frame(make_puzzle(10, 10, seed=1))
    for i in range(3):
        cv.imwrite(os.path.join(folder, f"img_{i}.png"), frame)
    src = video.VideoSource(folder)
    frames = [src.read() for _ in range(3)]
    check(all(f is not None and f.shape == frame.shape for f in frames), "folder source gives the 3 images")
    check(src.read() is None, "folder source returns None at the end")
    src.release()


def test_video_source_file():
    path = os.path.join(tempfile.mkdtemp(), "clip.avi")
    writer = cv.VideoWriter(path, cv.VideoWriter_fourcc(*"MJPG"), 15, (640, 360))
    for i in range(10):
        writer.write(np.full((360, 640, 3), 20 * i, np.uint8))
    writer.release()
    src = video.VideoSource(path)
    count = 0
    while src.read() is not None and count < 50:
        count += 1
    check(count == 10, f"video file source read {count} frames (expected 10), then None")
    src.release()


def test_bad_source():
    try:
        video.VideoSource("no_such_file_123.mp4")
        check(False, "a missing source must raise an error with a clear message")
    except NotImplementedError:
        raise
    except Exception as error:
        check(True, f"a missing source raises {type(error).__name__}: {error}")


def test_handle_key():
    keys = {ord("q"): "quit", 32: "pause", ord("s"): "snapshot", ord("r"): "reset", ord("d"): "debug", ord("x"): None}
    got = {k: video.handle_key(k) for k in keys}
    check(got == keys, f"handle_key maps q, space, s, r, d (got {got})")


def test_fps_meter():
    import time
    meter = video.FpsMeter()
    for _ in range(6):
        meter.start_frame()
        time.sleep(0.02)
        meter.stage("detect", 0.02)
        meter.end_frame()
    report = meter.report()
    check(20 < report["median_fps"] < 55, f"median FPS for 20 ms frames is {report['median_fps']:.1f} (about 50 or a bit less)")
    check("detect" in report["stages_ms"] and abs(report["stages_ms"]["detect"] - 20) < 2, "report has the time of the stage 'detect' in ms")


def test_save_snapshot():
    frame = np.random.default_rng(0).integers(0, 255, (72, 128, 3), dtype=np.uint8)
    path = video.save_snapshot(frame, tempfile.mkdtemp())
    check(os.path.exists(path) and np.array_equal(cv.imread(path), frame), "save_snapshot writes the original frame (PNG, no drawing)")


# ------------------------------------------------------------------ T1: التنضيف

def test_downscale():
    frame, _ = make_frame(make_puzzle(10, 10, seed=1))
    small, scale = pre.downscale(frame)
    check(small.shape[:2] == (360, 640), f"downscale gives 640 x 360 (got {small.shape[1]} x {small.shape[0]})")
    check(abs(scale - 2.0) < 1e-6, f"scale = 1280 / 640 = 2.0 (got {scale})")


def _paper_mask(truth, shape, grow=0):
    mask = np.zeros(shape[:2], np.uint8)
    cv.fillConvexPoly(mask, np.int32(truth["corners"]), 255)
    return mask


def test_to_binary():
    puzzle = make_puzzle(12, 12, seed=1)
    frame, truth = make_frame(puzzle, angle=15, tilt=0.1)
    small, scale = pre.downscale(frame)
    gray, binary = pre.to_binary(small)
    check(gray.shape == binary.shape == small.shape[:2], "to_binary returns gray and binary with the size of small")
    check(set(np.unique(binary)) <= {0, 255}, "binary has only 0 and 255")
    inside = cv.resize(_paper_mask(truth, frame.shape), (small.shape[1], small.shape[0])) > 0
    white = (binary[inside] > 0).mean()
    check(0.03 < white < 0.4, f"inside the grid the ink is white and the paper black ({100 * white:.0f}% white)")
    frame2, truth2 = make_frame(puzzle, angle=15, tilt=0.1, shadow=True, light=0.8)
    small2, _ = pre.downscale(frame2)
    _, binary2 = pre.to_binary(small2)
    inside2 = cv.resize(_paper_mask(truth2, frame2.shape), (small2.shape[1], small2.shape[0])) > 0
    white2 = (binary2[inside2] > 0).mean()
    check(white2 < 0.4, f"with a shadow the paper stays black ({100 * white2:.0f}% white). Adaptive threshold helps here")


def test_psnr_and_filters():
    frame, _ = make_frame(make_puzzle(12, 12, seed=1))
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    noisy = pre.add_noise(gray, 20)
    check(noisy.shape == gray.shape and noisy.dtype == np.uint8 and not np.array_equal(noisy, gray), "add_noise keeps size and uint8")
    check(pre.psnr(gray, gray) > 60, "psnr of an image with itself is very big")
    p = pre.psnr(gray, noisy)
    check(15 < p < 30, f"psnr with noise sigma 20 is {p:.1f} dB (about 22)")
    rows = pre.compare_filters(gray, noisy)
    names = sorted(r["filter"] for r in rows)
    check(names == ["bilateral", "gaussian", "median"], f"compare_filters has the 3 filters (got {names})")
    check(all(r["psnr"] > p and r["ms"] >= 0 for r in rows), "every filter improves the PSNR and has a time in ms")
    for r in rows:
        print(f"          {r['filter']:<10} PSNR {r['psnr']:.1f} dB   {r['ms']:.2f} ms")


def test_motion_blur():
    frame, _ = make_frame(make_puzzle(12, 12, seed=1))
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    blurred = pre.motion_blur(gray, 15, 0)
    sharp = cv.Laplacian(gray, cv.CV_64F).var()
    soft = cv.Laplacian(blurred, cv.CV_64F).var()
    check(blurred.shape == gray.shape and soft < 0.5 * sharp, f"motion_blur makes the image less sharp ({sharp:.0f} -> {soft:.0f})")


def test_compare_thresholds():
    puzzle = make_puzzle(12, 12, seed=1)
    frame, truth = make_frame(puzzle)
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    x, y, w, h = cv.boundingRect(np.int32(truth["corners"]))
    gray = gray[y:y + h, x:x + w].copy()                                  # the grid only
    gray[:, : w // 2] = (gray[:, : w // 2] * 0.4).astype(np.uint8)      # a hard shadow on the left half
    otsu, adaptive = pre.compare_thresholds(gray)
    o, a = (otsu > 0).mean(), (adaptive > 0).mean()
    check(otsu.shape == adaptive.shape == gray.shape, "compare_thresholds returns two binary images")
    check(a < 0.3 < o, f"with a shadow, Otsu marks the shadow as ink ({100 * o:.0f}% white), adaptive does not ({100 * a:.0f}%)")


# ------------------------------------------------------------------ T3: البحث

def _spells(letters, cells, word):
    return "".join(letters[r][c] for r, c in cells) == word


def test_load_words():
    path = os.path.join(tempfile.mkdtemp(), "words.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("pixel\n\n  Camera  \nPIXEL\nvision\n\n")
    words = search.load_words(path)
    check(words == ["PIXEL", "CAMERA", "VISION"], f"load_words: capital letters, no spaces, no empty lines, no repeats (got {words})")


def test_find_exact():
    puzzle = make_puzzle(12, 12, seed=3)
    letters = puzzle["letters"]
    for word in puzzle["words"]:
        found = search.find_exact(letters, word)
        want = {frozenset(c) for c in puzzle["answers"][word]}
        got = {frozenset(m[2]) for m in found}
        ok = got == want and all(_spells(letters, m[2], word) for m in found)
        note = " (repeated word: all places)" if len(want) > 1 else ""
        note += " (palindrome: once)" if word == word[::-1] else ""
        check(ok, f"find_exact {word}: {len(got)} place(s), expected {len(want)}{note}")
    check(search.find_exact(letters, puzzle["missing"]) == [], f"find_exact returns [] for a missing word ({puzzle['missing']})")
    m = search.find_exact(letters, puzzle["words"][1])[0]
    (r, c), (dr, dc), cells = m
    check(cells[0] == (r, c) and cells[1] == (r + dr, c + dc), "a match is (start, direction, cells) and cells start at start")


def _corrupt(readings, cells, word, conf, how_many=1):
    for (r, c), ch in list(zip(cells, word))[1:1 + how_many]:
        wrong = "O" if ch != "O" else "Q"
        readings[r][c].letter = wrong
        readings[r][c].confidence = conf
        readings[r][c].top3 = [(wrong, 0.6), (ch, 0.58), ("G", 0.4)]


def test_find_tolerant():
    puzzle = make_puzzle(12, 12, seed=3)
    word = "CAMERA"
    cells = puzzle["answers"][word][0]
    readings = readings_from_letters(puzzle["letters"])
    _corrupt(readings, cells, word, conf=0.3, how_many=1)
    check(search.find_exact([[x.letter for x in row] for row in readings], word) == [], "after one wrong letter, the exact search fails")
    hit = search.find_tolerant(readings, word)
    check(hit is not None and set(hit[2]) == set(cells), "find_tolerant finds it: the wrong cell has low confidence and the right letter in top3")
    sure = readings_from_letters(puzzle["letters"])
    _corrupt(sure, cells, word, conf=0.95, how_many=1)
    check(search.find_tolerant(sure, word) is None, "find_tolerant does NOT accept a wrong letter with high confidence")
    three = readings_from_letters(puzzle["letters"])
    _corrupt(three, cells, word, conf=0.3, how_many=3)
    check(search.find_tolerant(three, word) is None, "find_tolerant does NOT accept 3 wrong letters (max 2)")
    check(search.find_tolerant(readings_from_letters(puzzle["letters"]), puzzle["missing"]) is None, "find_tolerant does not invent a missing word")


def test_search_words():
    puzzle = make_puzzle(12, 12, seed=3)
    words = puzzle["words"] + [puzzle["missing"]]
    readings = readings_from_letters(puzzle["letters"])
    _corrupt(readings, puzzle["answers"]["CAMERA"][0], "CAMERA", conf=0.3)
    results = search.search_words(readings, words)
    check([r.word for r in results] == words, "search_words keeps the order of the words")
    by = {r.word: r for r in results}
    check(all(by[w].found for w in puzzle["words"]), "all the words in the grid are found")
    check(not by[puzzle["missing"]].found, "the missing word is not found")
    check(by["CAMERA"].uncertain and not by["PIXEL"].uncertain, "CAMERA (found with a doubt) is uncertain, PIXEL is not")
    first = puzzle["words"][0]
    check(len(by[first].other_matches) == len(puzzle["answers"][first]) - 1, f"the repeated word {first}: the other place is in other_matches")
    check(by["PIXEL"].direction in [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)], "direction is one of the 8 directions (dr, dc)")


def test_search_speed():
    puzzle = make_puzzle(16, 16, words=["PIXEL", "CAMERA", "VISION", "CORNER", "MATRIX", "FILTER", "LEVEL", "SOBEL", "CANNY", "HOUGH"], seed=5)
    readings = readings_from_letters(puzzle["letters"])
    _, ms = timed(search.search_words, readings, puzzle["words"] + ["ZEBRA"])
    check(ms < 50, f"search_words on 16 x 16 with 11 words takes {ms:.1f} ms (want < 50 ms)")


if __name__ == "__main__":
    run([test_parse_args, test_video_source_folder, test_video_source_file, test_bad_source, test_handle_key,
         test_fps_meter, test_save_snapshot, test_downscale, test_to_binary, test_psnr_and_filters, test_motion_blur,
         test_compare_thresholds, test_load_words, test_find_exact, test_find_tolerant, test_search_words, test_search_speed])
