"""
t1_video.py: T1، جلب الصورة وحلقة العرض والتنضيف والتجارب.
المسؤول: P1

الدخل والخرج لكل تابع مكتوب فوقه. لا تغيّروا الأسماء أو شكل الدخل والخرج بدون موافقة مسؤول الدمج.
التجربة: python -m ar_wordsearch.t1_video [source]   (أو زر Run بـ VSCode)
الاختبار: python tests/test_p1_video_search.py
"""

from __future__ import annotations

# زر Run بـ VSCode: شغّل الملف كجزء من الـ Package (لا تحذفوه)
if __name__ == "__main__" and not __package__:
    import os
    import runpy
    import sys
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path[0] = _root
    os.chdir(_root)
    runpy.run_module("ar_wordsearch." + os.path.splitext(os.path.basename(__file__))
                     [0], run_name="__main__", alter_sys=True)
    sys.exit()

from typing import Optional

import argparse
import cv2 as cv
import numpy as np
import time
import os
from datetime import datetime
from .contract import DETECT_WIDTH


def parse_args(argv=None):
    """قراءة خيارات أمر التشغيل.
    الدخل : argv قائمة نصوص أو None (يعني sys.argv).
    الخرج : argparse.Namespace فيه: source (str)، words (str)، mirror (bool)، debug (bool).
    مثال  : python -m ar_wordsearch --source 0 --words words.txt --mirror
    """
    parser = argparse.ArgumentParser(
        description="AR Word Search Solver"
    )

    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index, video file, or image folder"
    )

    parser.add_argument(
        "--words",
        type=str,
        default="words.txt",
        help="Path to words file"
    )

    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Mirror camera frames horizontally"
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode"
    )

    return parser.parse_args(argv)


class VideoSource:
    """مصدر واحد بنفس الواجهة: كاميرا أو ملف فيديو أو مجلد صور."""

    def __init__(self, source: str, width: int = 1280, height: int = 720):
        import os

        self.source = str(source)
        self.capture = None
        self.image_files = []
        self.image_index = 0
        self.is_folder = False

        # Case 1: Source is a folder containing images
        if os.path.isdir(self.source):
            self.is_folder = True

            supported_extensions = (
                ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
            )

            self.image_files = sorted(
                os.path.join(self.source, filename)
                for filename in os.listdir(self.source)
                if filename.lower().endswith(supported_extensions)
                and os.path.isfile(os.path.join(self.source, filename))
            )

            if not self.image_files:
                raise RuntimeError(
                    f"No supported images found in folder: {self.source}"
                )

        # Case 2: Source is a camera index or a video file
        else:
            camera_index = (
                int(self.source) if self.source.isdigit() else self.source
            )

            self.capture = cv.VideoCapture(camera_index)

            if not self.capture.isOpened():
                self.capture.release()
                self.capture = None
                raise RuntimeError(
                    f"Could not open video source: {self.source}"
                )

            # Set resolution only for camera sources
            if isinstance(camera_index, int):
                self.capture.set(cv.CAP_PROP_FRAME_WIDTH, width)
                self.capture.set(cv.CAP_PROP_FRAME_HEIGHT, height)

    def read(self) -> Optional[np.ndarray]:

        # Read next image from folder
        if self.is_folder:
            while self.image_index < len(self.image_files):
                path = self.image_files[self.image_index]
                self.image_index += 1

                frame = cv.imread(path, cv.IMREAD_COLOR)

                if frame is not None:
                    return frame

            return None

        # Read next frame from video or camera
        if self.capture is None:
            return None

        success, frame = self.capture.read()

        if not success:
            return None

        return frame

    def release(self) -> None:

        if self.capture is not None:
            self.capture.release()
            self.capture = None


class FpsMeter:
    def __init__(self):
        self.frame_start = None
        self.frame_times = []
        self.stage_times = {}

    def start_frame(self) -> None:
        self.frame_start = time.perf_counter()

    def stage(self, name: str, seconds: float) -> None:
        if name not in self.stage_times:
            self.stage_times[name] = []

        self.stage_times[name].append(seconds)

    def end_frame(self) -> float:
        if self.frame_start is None:
            raise RuntimeError("start_frame() must be called first")

        elapsed = time.perf_counter() - self.frame_start
        self.frame_times.append(elapsed)
        self.frame_start = None

        if elapsed <= 0:
            return 0.0

        return 1.0 / elapsed

    def report(self) -> dict:
        valid_times = [t for t in self.frame_times if t > 0]

        median_fps = (
            float(np.median([1.0 / t for t in valid_times]))
            if valid_times else 0.0
        )

        stages_ms = {
            name: float(np.mean(times) * 1000)
            for name, times in self.stage_times.items()
            if times
        }

        return {
            "median_fps": median_fps,
            "stages_ms": stages_ms
        }


def handle_key(key: int):
    key = key & 0xFF

    keys = {
        ord("q"): "quit",
        ord("Q"): "quit",
        32: "pause",
        ord("s"): "snapshot",
        ord("S"): "snapshot",
        ord("r"): "reset",
        ord("R"): "reset",
        ord("d"): "debug",
        ord("D"): "debug",
        27: "quit",
    }

    return keys.get(key)


def save_snapshot(frame, folder="snapshots"):
    os.makedirs(folder, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = os.path.join(folder, f"snapshot_{timestamp}.png")

    success = cv.imwrite(path, frame)

    if not success:
        raise RuntimeError(f"Could not save snapshot: {path}")

    return path


# ----------------------------------------------------------------------------- التنضيف والتجارب


def downscale(frame: np.ndarray, target_width: int = DETECT_WIDTH):
    height, width = frame.shape[:2]

    if width <= target_width:
        return frame.copy(), 1.0

    scale = width / target_width
    target_height = int(round(height / scale))

    small = cv.resize(
        frame,
        (target_width, target_height),
        interpolation=cv.INTER_AREA
    )

    return small, scale


def to_binary(small: np.ndarray, use_clahe: bool = True) -> tuple:
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)

    gray = cv.GaussianBlur(gray, (5, 5), 0)

    if use_clahe:
        clahe = cv.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )
        gray = clahe.apply(gray)

    binary = cv.adaptiveThreshold(
        gray,
        255,
        cv.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv.THRESH_BINARY_INV,
        31,
        9
    )

    return gray, binary


def add_noise(image: np.ndarray, sigma: float) -> np.ndarray:
    noise = np.random.normal(
        0,
        sigma,
        image.shape
    )

    noisy = image.astype(np.float32) + noise

    return np.clip(noisy, 0, 255).astype(np.uint8)


def motion_blur(
    image: np.ndarray,
    length: int,
    angle: float = 0.0
) -> np.ndarray:

    length = max(1, int(length))

    kernel = np.zeros((length, length), dtype=np.float32)
    center = length // 2

    cv.line(
        kernel,
        (0, center),
        (length - 1, center),
        1,
        thickness=1
    )

    if angle != 0:
        matrix = cv.getRotationMatrix2D(
            (center, center),
            angle,
            1.0
        )

        kernel = cv.warpAffine(
            kernel,
            matrix,
            (length, length)
        )

    total = kernel.sum()

    if total > 0:
        kernel /= total

    return cv.filter2D(image, -1, kernel)


def psnr(reference: np.ndarray, test: np.ndarray) -> float:
    reference = reference.astype(np.float64)
    test = test.astype(np.float64)

    mse = np.mean((reference - test) ** 2)

    if mse == 0:
        return 100.0

    return float(20 * np.log10(255.0 / np.sqrt(mse)))


def compare_filters(
    clean: np.ndarray,
    noisy: np.ndarray,
    k: int = 5
) -> list:

    import time

    k = max(3, int(k))
    if k % 2 == 0:
        k += 1

    filters = {
        "gaussian": lambda img: cv.GaussianBlur(img, (k, k), 0),
        "median": lambda img: cv.medianBlur(img, k),
        "bilateral": lambda img: cv.bilateralFilter(
            img, k * 2 - 1, 75, 75
        )
    }

    rows = []

    for name, function in filters.items():
        start = time.perf_counter()

        filtered = function(noisy)

        elapsed = (time.perf_counter() - start) * 1000

        rows.append({
            "filter": name,
            "psnr": psnr(clean, filtered),
            "ms": float(elapsed)
        })

    return rows


def compare_thresholds(gray: np.ndarray) -> tuple:
    _, otsu = cv.threshold(
        gray,
        0,
        255,
        cv.THRESH_BINARY_INV + cv.THRESH_OTSU
    )

    adaptive = cv.adaptiveThreshold(
        gray,
        255,
        cv.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv.THRESH_BINARY_INV,
        31,
        9
    )

    return otsu, adaptive


# =====================================================================================
# التجربة: python -m ar_wordsearch.t1_video  (أو زر Run بـ VSCode)
#          python -m ar_wordsearch.t1_video 0  للكاميرا
# بتعرض الفيديو وجنبه binary وFPS. q للخروج.
# =====================================================================================
def _demo():
    import sys
    from .fakes import asset
    source = sys.argv[1] if len(sys.argv) > 1 else asset("sample_video.mp4")
    video = VideoSource(source)
    meter = FpsMeter()
    while True:
        frame = video.read()
        if frame is None:
            break
        meter.start_frame()
        small, scale = downscale(frame)
        gray, binary = to_binary(small)
        fps = meter.end_frame()
        view = np.hstack([small, cv.cvtColor(binary, cv.COLOR_GRAY2BGR)])
        cv.putText(view, f"{fps:.0f} FPS", (10, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv.imshow("T1: frame | binary", view)
        if handle_key(cv.waitKey(1) & 0xFF) == "quit":
            break
    video.release()
    cv.destroyAllWindows()
    print(meter.report())


if __name__ == "__main__":
    from .fakes import run_demo
    run_demo(_demo)
