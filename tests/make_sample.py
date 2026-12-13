"""
make_sample.py: يصنع ملفات المثال في assets/ (شغّلوه مرة وحدة، أو إذا انحذفت الملفات).
التشغيل (من مجلد project):  python tests/make_sample.py

يصنع:
    assets/sample_sheet.png   ورقة المثال للطباعة (نفس حروف fakes.py وكلمات words.txt)
    assets/sample_frame.png   صورة "كاميرا" صناعية للورقة مائلة
    assets/sample_video.mp4   فيديو 100 صورة: ثابت، ثم حركة ودوران، ثم يد فوق جزء، ثم رجوع
    assets/sample_truth.json  الزوايا الحقيقية لكل صورة (تستعملها fakes.py حتى تكون النتائج الوهمية بمكانها)
"""

import json
import os
import sys

import cv2 as cv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from test_data import render_sheet, make_frame, add_hand, find_fonts      # noqa: E402
from ar_wordsearch.fakes import FAKE_LETTERS, FAKE_ANSWERS                  # noqa: E402


def sample_puzzle():
    letters = [list(row) for row in FAKE_LETTERS]
    answers = {w: [[(r + i * dr, c + i * dc) for i in range(n)]] for w, ((r, c), (dr, dc), n) in FAKE_ANSWERS.items()}
    return {"letters": letters, "rows": 12, "cols": 12, "words": list(FAKE_ANSWERS), "answers": answers, "missing": "ZEBRA"}


def thumb(frame):
    """صورة صغيرة 32 x 18 رمادية، لتعرف fakes.py أي صورة من المثال هي."""
    return cv.resize(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), (32, 18), interpolation=cv.INTER_AREA).astype(int).ravel().tolist()


def main():
    assets = os.path.join(ROOT, "assets")
    os.makedirs(assets, exist_ok=True)
    puzzle = sample_puzzle()
    fonts = find_fonts(1)
    font = fonts[0] if fonts else None

    printable, _ = render_sheet(puzzle, cell=110, font_path=font, frame_thickness=14)
    cv.imwrite(os.path.join(assets, "sample_sheet.png"), printable)

    sheet = render_sheet(puzzle, font_path=font)
    frame, truth = make_frame(puzzle, angle=12, tilt=0.12, scale=0.82, sheet=sheet)
    cv.imwrite(os.path.join(assets, "sample_frame.png"), frame)

    poses = []
    for i in range(100):
        if i < 20:
            t = 0.0
        elif i < 60:
            t = (i - 20) / 40
        else:
            t = 1.0 - (i - 60) / 40
        poses.append(dict(center=(610 + 70 * t, 360 + 15 * t), scale=0.82 - 0.08 * t, angle=-4 + 22 * t, tilt=0.05 + 0.12 * t))
    writer = cv.VideoWriter(os.path.join(assets, "sample_video.mp4"), cv.VideoWriter_fourcc(*"mp4v"), 15, (1280, 720))
    truths = {"sample_frame": truth["corners"].tolist(), "video": [], "thumbs": [thumb(frame)]}
    for i, pose in enumerate(poses):
        f, tr = make_frame(puzzle, sheet=sheet, seed=1, **pose)
        if 50 <= i < 72:
            f = add_hand(f, tr["centers"][4, 9], axes=(55, 90))
        writer.write(f)
        truths["video"].append(tr["corners"].tolist())
        truths["thumbs"].append(thumb(f))
    writer.release()
    with open(os.path.join(assets, "sample_truth.json"), "w") as f:
        json.dump(truths, f)
    print("saved assets/sample_sheet.png, sample_frame.png, sample_video.mp4, sample_truth.json")


if __name__ == "__main__":
    main()
