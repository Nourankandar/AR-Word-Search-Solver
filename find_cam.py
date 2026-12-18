import cv2 as cv
import numpy as np
from ar_wordsearch.t2_grid import detect_grid
from ar_wordsearch.t4_track import sharpness

cap = cv.VideoCapture(1)
cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
prev = None
while True:
    ok, f = cap.read()
    if not ok:
        break
    g = detect_grid(f)
    s = sharpness(cv.cvtColor(f, cv.COLOR_BGR2GRAY))
    move = None
    if g is not None:
        if prev is not None:
            move = float(np.linalg.norm(g.corners - prev, axis=1).max())
        prev = g.corners
    else:
        prev = None
    size = f"{g.rows}x{g.cols}" if g is not None else None
    move_txt = None if move is None else round(move, 1)
    text = f"{f.shape[1]}x{f.shape[0]} sharp={s:.0f} grid={size} move={move_txt}"
    cv.putText(f, text, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv.imshow("live check", f)
    if cv.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()