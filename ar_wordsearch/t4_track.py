import cv2 as cv
import numpy as np

from .contract import CELL, CellReading, Grid, State, WordResult
from .fakes import dep

detect_grid = dep("t2_grid", "detect_grid")
make_warp = dep("t2_grid", "make_warp")
cell_centers = dep("t2_grid", "cell_centers")
read_grid = dep("t3_read", "read_grid")
choose_orientation = dep("t3_search", "choose_orientation")
search_words = dep("t3_search", "search_words")


def sharpness(gray: np.ndarray) -> float:
    laplacian = cv.Laplacian(gray, cv.CV_64F)
    variance = np.var(laplacian)
    return float(variance)


def is_still(corner_history: list, tol: float = 2.0, n: int = 5) -> bool:
    if len(corner_history) < n:
        return False
    recent_frames = corner_history[-n:]
    recent_frames = np.array(recent_frames, dtype=np.float32)
    reference = recent_frames[0]
    for frame in recent_frames[1:]:
        distances = np.linalg.norm(reference - frame, axis=1)
        if np.any(distances >= tol):
            return False
    return True


class LetterVoter:

    def __init__(self, rows: int, cols: int, needed: int = 5):
        self.rows = rows
        self.cols = cols
        self.needed = needed
        self.history = []

    def add(self, readings: list) -> None:
        self.history.append(readings)

    def ready(self) -> bool:
        return len(self.history) >= self.needed

    def result(self) -> list:
        final_grid = []

        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                votes = {}

                for frame in self.history:
                    cell = frame[r][c]
                    letter = cell.letter
                    confidence = cell.confidence
                    if letter not in votes:
                        votes[letter] = 0
                    votes[letter] += confidence

                sorted_letters = sorted(votes, key=votes.get, reverse=True)
                top3 = []
                for letter in sorted_letters[:3]:
                    score = votes[letter] / len(self.history)
                    top3.append((letter, score))

                best_letter = top3[0][0]
                final_confidence = top3[0][1]
                final_cell = CellReading(
                    letter=best_letter,
                    confidence=final_confidence,
                    top3=top3
                )
                row.append(final_cell)

            final_grid.append(row)

        return final_grid


class Tracker:

    def _detect_points(self, gray, corners):
        mask = np.zeros_like(gray)
        points = corners.astype(np.int32)
        cv.fillConvexPoly(mask, points, 255)
        return cv.goodFeaturesToTrack(
            image=gray,
            maxCorners=120,
            qualityLevel=0.01,
            minDistance=7,
            mask=mask,
            blockSize=7
        )

    def start(self, gray: np.ndarray, corners: np.ndarray) -> None:

        self.prev_gray = gray.copy()
        self.corners = corners.copy()
        self.prev_points = self._detect_points(self.prev_gray, corners)

    def update(self, gray: np.ndarray) -> tuple:
        if self.prev_points is None or len(self.prev_points) < 30:
            return False, self.corners, {}

        x, y, w, h = cv.boundingRect(self.corners)
        x0 = max(0, x - 40)
        y0 = max(0, y - 40)
        roi = np.s_[y0 : y + h + 40, x0 : x + w + 40]
        offset = np.float32([x0, y0])

        next_points, status, error = cv.calcOpticalFlowPyrLK(
            self.prev_gray[roi],
            gray[roi],
            self.prev_points - offset,
            None,
            winSize=(15, 15),
            maxLevel=2
        )

        if next_points is None or status is None:
            return False, self.corners, {}

        back_points, back_status, back_error = cv.calcOpticalFlowPyrLK(
            gray[roi],
            self.prev_gray[roi],

            next_points,
            None,
            winSize=(15, 15),
            maxLevel=2
        )

        if back_points is None or back_status is None:
            return False, self.corners, {}

        next_points += offset
        back_points += offset
        original = self.prev_points.reshape(-1, 2)
        returned = back_points.reshape(-1, 2)
        fb_error = np.linalg.norm(original - returned, axis=1)

        forward_ok = status.ravel() == 1
        backward_ok = back_status.ravel() == 1
        error_ok = fb_error <= 1.0
        good = forward_ok & backward_ok & error_ok

        good_old = self.prev_points[good]
        good_new = next_points[good]
        if len(good_new) < 30:
            return False, self.corners, {}

        H, inlier_mask = cv.findHomography(
            good_old,
            good_new,
            cv.RANSAC,
            3.0
        )

        if H is None or inlier_mask is None:
            return False, self.corners, {}

        inlier_count = np.sum(inlier_mask)
        inlier_ratio = inlier_count / len(good_new)
        if inlier_ratio < 0.5:
            return False, self.corners, {}

        projected = cv.perspectiveTransform(good_old, H)
        errors = np.linalg.norm(
            projected.reshape(-1, 2) - good_new.reshape(-1, 2),
            axis=1
        )
        inliers = inlier_mask.ravel() == 1
        reprojection_error = np.mean(errors[inliers])
        if reprojection_error > 3.0:
            return False, self.corners, {}

        old_corners = self.corners.reshape(-1, 1, 2)
        new_corners = cv.perspectiveTransform(old_corners, H)
        new_corners = new_corners.reshape(4, 2)
        if not np.all(np.isfinite(new_corners)):
            return False, self.corners, {}
        if not cv.isContourConvex(new_corners):
            return False, self.corners, {}

        old_area = cv.contourArea(old_corners)
        new_area = cv.contourArea(new_corners)
        if old_area <= 0:
            return False, self.corners, {}
        area_ratio = new_area / old_area
        if area_ratio < 0.5 or area_ratio > 2.0:
            return False, self.corners, {}

        tracked_points = good_new[inliers]
        if len(tracked_points) < 30:
            return False, self.corners, {}

        if len(tracked_points) < 80:
            fresh_points = self._detect_points(gray, new_corners)
            if fresh_points is not None:
                if len(fresh_points) > len(tracked_points):
                    tracked_points = fresh_points

        self.prev_gray = gray.copy()
        self.prev_points = tracked_points.copy()
        self.corners = new_corners.copy()

        info = {
            "points": len(tracked_points),
            "inlier_ratio": float(inlier_ratio),
            "reprojection_error": float(reprojection_error)
        }

        return True, self.corners, info


class OcclusionDetector:

    def set_reference(self, warped_gray: np.ndarray,
                      rows: int, cols: int) -> None:
        self.reference = warped_gray.copy()
        self.rows = rows
        self.cols = cols
        self.occlusion_count = np.zeros(
            (rows, cols), dtype=np.int32
        )
        self.change_count = 0

    def update(self, warped_gray: np.ndarray) -> tuple:
        diff = cv.absdiff(self.reference, warped_gray)
        cells = diff.reshape(
            self.rows, CELL,
            self.cols, CELL
        )
        cell_diff = cells.mean(axis=(1, 3))

        covered = cell_diff > 25
        self.occlusion_count[covered] += 1
        self.occlusion_count[~covered] = 0
        occluded = self.occlusion_count >= 3

        changed_ratio = np.mean((cell_diff > 8) & ~occluded)
        if changed_ratio > 0.5:
            self.change_count += 1
        else:
            self.change_count = 0

        paper_changed = self.change_count >= 5

        return occluded, paper_changed


class StateMachine:

    def __init__(self, templates: dict, words: list):
        self.templates = templates
        self.words = words

        self.total_frames = 0
        self.full_detections = 0
        self.reset()

    def reset(self) -> None:
        self.state = State.SEARCH
        self.grid = None
        self.results = []
        self.corner_history = []
        self.readings = None
        self.occluded = None

        self.tracker = Tracker()
        self.detector = OcclusionDetector()
        self.voter = None

    def detection_ratio(self) -> float:
        if self.total_frames == 0:
            return 0.0
        return self.full_detections / self.total_frames

    def step(self, frame: np.ndarray) -> dict:
        self.total_frames += 1
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        full_detection = False

        if self.state in (State.SEARCH, State.LOCK):
            self.grid = detect_grid(frame)
            self.full_detections += 1
            full_detection = True
            if self.grid is None:
                self.state = State.SEARCH
                self.corner_history = []
            else:
                self.state = State.LOCK
                self.corner_history.append(
                    self.grid.corners.copy()
                )
                self.corner_history = self.corner_history[-5:]

                stable = is_still(self.corner_history)
                clear = sharpness(gray) > 500

                if stable and clear:
                    self.grid, _, _ = choose_orientation(
                        self.grid,
                        frame,
                        self.templates,
                        self.words
                    )

                    self.tracker.start(
                        gray,
                        self.grid.corners
                    )
                    self.voter = LetterVoter(
                        self.grid.rows,
                        self.grid.cols
                    )
                    self.state = State.READ

        elif self.state in (State.READ, State.TRACK):
            ok, corners, info = self.tracker.update(gray)

            if not ok:
                self.state = State.LOST
                self.grid = None
            else:
                self.grid.corners = corners
                warped, H, H_inv = make_warp(
                    frame,
                    corners,
                    self.grid.rows,
                    self.grid.cols
                )

                self.grid.warped = warped
                self.grid.H = H
                self.grid.H_inv = H_inv
                self.grid.centers = cell_centers(
                    self.grid.rows,
                    self.grid.cols,
                    H_inv
                )

                if self.state == State.READ:
                    if sharpness(gray) > 500:
                        readings = read_grid(
                            self.grid,
                            self.templates
                        )
                        self.voter.add(readings)

                        if self.voter.ready():
                            self.readings = self.voter.result()
                            self.results = search_words(
                                self.readings,
                                self.words
                            )
                            warped_gray = cv.cvtColor(
                                self.grid.warped,
                                cv.COLOR_BGR2GRAY
                            )

                            self.detector.set_reference(
                                warped_gray,
                                self.grid.rows,
                                self.grid.cols
                            )
                            self.state = State.TRACK

                elif self.state == State.TRACK:
                    warped_gray = cv.cvtColor(
                        self.grid.warped,
                        cv.COLOR_BGR2GRAY
                    )
                    self.occluded, paper_changed = self.detector.update(
                        warped_gray
                    )

                    if paper_changed:
                        self.reset()

        elif self.state == State.LOST:
            self.reset()

        return {
            "state": self.state,
            "grid": self.grid,
            "results": self.results,
            "occluded": self.occluded,
            "full_detection": full_detection
        }
