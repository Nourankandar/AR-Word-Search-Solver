"""
__main__.py: يربط المراحل الخمس بتطبيق واحد.
المسؤول: مسؤول الدمج. باقي الفريق ما بيعدّل هون.

التشغيل (من مجلد project):
    python -m ar_wordsearch --source assets/sample_video.mp4      فيديو المثال (بدون كاميرا)
    python -m ar_wordsearch --source 0 --words words.txt          الكاميرا
    python -m ar_wordsearch --source snapshots                    مجلد صور
    خيارات: --mirror (كاميرا بتعكس الصورة)، --debug
المفاتيح: q أو Esc خروج · space إيقاف مؤقت · s حفظ Snapshot · r Reset · d Debug

التطبيق بيشتغل من أول يوم: كل مرحلة لسا ما انكتبت بيُستعمل بديلها من fakes.py،
وبيظهر بأعلى الشاشة بالأحمر "FAKE: ..." مع أسماء الملفات الوهمية. لما يختفي السطر، كل شي حقيقي.
بالآخر بيحفظ results/run_report.json (FPS الوسيط، وزمن المراحل، ونسبة الكشف الكامل).
"""

from __future__ import annotations

import json
import os
import sys
import time

import cv2 as cv
import numpy as np

from . import fakes
from . import t1_video, t4_track, t5_draw
from .fakes import USED, dep
from .contract import CELL, State

# التوابع: الحقيقي إذا انكتب، وإلا الوهمي
parse_args = dep("t1_video", "parse_args")
handle_key = dep("t1_video", "handle_key")
save_snapshot = dep("t1_video", "save_snapshot")
load_words = dep("t3_search", "load_words")
load_templates = dep("t3_read", "load_templates")
word_colors = dep("t5_draw", "word_colors")
draw_lines = dep("t5_draw", "draw_lines")
project_overlay = dep("t5_draw", "project_overlay")
draw_status_bar = dep("t5_draw", "draw_status_bar")
draw_debug = dep("t5_draw", "draw_debug")


class Safe:
    """غلاف لـ Class: بيستعمل الحقيقي، وأي تابع فيه لسا ما انكتب بيروح للوهمي (اللي بينعمل وقت الحاجة بس)."""

    def __init__(self, name, make_real, make_fake):
        self.name, self.make_fake, self.fake = name, make_fake, None
        try:
            self.real = make_real()
        except NotImplementedError:
            self.real = None
            USED.add(name)

    def __getattr__(self, attr):
        def call(*args, **kwargs):
            if self.real is not None:
                try:
                    return getattr(self.real, attr)(*args, **kwargs)
                except NotImplementedError:
                    USED.add(self.name)
            if self.fake is None:
                self.fake = self.make_fake()
            return getattr(self.fake, attr)(*args, **kwargs)
        return call


def main(argv=None) -> int:
    args = parse_args(argv)
    words = load_words(args.words)
    templates = load_templates("assets/templates")
    if not templates and "t3_read" not in USED:
        print("WARNING: assets/templates is empty. P3: build the templates first (python -m ar_wordsearch.t3_read).")

    source = Safe("t1_video", lambda: t1_video.VideoSource(args.source), lambda: fakes.FakeSource(args.source))
    meter = Safe("t1_video", t1_video.FpsMeter, fakes.FakeMeter)
    machine = Safe("t4_track", lambda: t4_track.StateMachine(templates, words), lambda: fakes.FakeStateMachine(templates, words))
    smoother = Safe("t5_draw", t5_draw.PoseSmoother, fakes.PoseSmoother)
    colors = word_colors(max(len(words), 1))

    # النافذة: قابلة للتكبير والتصغير بالماوس، وبتفتح بحجم بيوسع بالشاشة (الصورة 1280x720 أكبر من شاشة اللابتوب)
    cv.namedWindow("AR Word Search", cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
    cv.resizeWindow("AR Word Search", 960, 540)

    debug, paused, fps = args.debug, False, 0.0
    wait_ms = 1 if str(args.source).isdigit() else 30   # فيديو أو صور: اعرضها بسرعة طبيعية (~30 صورة بالثانية). الكاميرا: بأسرع شي
    shown, frame, last_results, cache_key, layer = None, None, [], None, None
    while True:
        if not paused:
            frame = source.read()
            if frame is None:                       # خلص الفيديو: خلّي آخر صورة عالشاشة لحتى تكبس أي زر
                if shown is not None:
                    end = shown.copy()
                    cv.putText(end, "END: press any key to close", (10, 70), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    cv.imshow("AR Word Search", end)
                    cv.waitKey(0)
                break
            if args.mirror:
                frame = cv.flip(frame, 1)
            meter.start_frame()

            # T4 (وجوّاه T2 وT3)
            t0 = time.perf_counter()
            out = machine.step(frame)
            meter.stage("machine", time.perf_counter() - t0)
            grid, results, state = out["grid"], out["results"], out["state"]
            if results:
                last_results = results

            # T5
            t0 = time.perf_counter()
            shown = frame.copy()

            # ========== رسم مربع حول الشبكة إذا موجودة ==========
            if grid is not None:
                # رسم المربع الأخضر حول الشبكة
                pts = np.int32(np.round(grid.corners)).reshape(-1, 1, 2)
                cv.polylines(shown, [pts], True, (0, 255, 0), 3)   # أخضر سميك
                
                # كتابة حجم الشبكة
                cv.putText(shown, f"Grid: {grid.rows}x{grid.cols}", (10, 60),
                        cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                # إذا ما لقى الشبكة
                cv.putText(shown, "لم استطع ايجاد الشبكة", (30, 80),
                        cv.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            # ==================================================

            if grid is not None and results and state == State.TRACK:
                corners = smoother.smooth(grid.corners)
                dst = np.float32([[0, 0], [grid.cols * CELL, 0], [grid.cols * CELL, grid.rows * CELL], [0, grid.rows * CELL]])
                H_inv = cv.getPerspectiveTransform(dst, np.float32(corners))
                occluded = out.get("occluded")
                key = (tuple((r.word, r.found, r.uncertain) for r in results), grid.rows, None if occluded is None else occluded.tobytes())
                if key != cache_key:
                    layer = draw_lines(results, grid.rows, grid.cols, colors, occluded)
                    cache_key = key
                shown = project_overlay(shown, layer[0], layer[1], H_inv)
            shown = draw_status_bar(shown, last_results, colors, state, fps)
            if debug:
                shown = draw_debug(shown, grid, None)
            meter.stage("draw", time.perf_counter() - t0)
            if USED:
                cv.putText(shown, "FAKE: " + ", ".join(sorted(USED)), (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            fps = meter.end_frame()

        cv.imshow("AR Word Search", shown)
        action = handle_key(cv.waitKey(wait_ms) & 0xFF)
        if action == "quit":
            break
        if action == "pause":
            paused = not paused
        elif action == "snapshot" and frame is not None:
            print("saved", save_snapshot(frame))
        elif action == "debug":
            debug = not debug
        elif action == "reset":
            machine.reset()
            smoother.reset()
            cache_key, last_results = None, []

    source.release()
    cv.destroyAllWindows()
    report = meter.report()
    report["detection_ratio"] = machine.detection_ratio()
    report["fake_parts"] = sorted(USED)
    os.makedirs("results", exist_ok=True)
    with open("results/run_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("report:", report)
    return 0


if __name__ == "__main__":
    sys.exit(main())