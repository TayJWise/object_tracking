# matcher.py — fallback NCC template matcher

import cv2 as cv
import numpy as np
import config as C

def tm_search(frame_bgr, tpl_bgr):
    gray = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)
    tgray = cv.cvtColor(tpl_bgr, cv.COLOR_BGR2GRAY)
    th, tw = tgray.shape[:2]
    best_bbox, best_score = None, 0.0
    for s in C.tm_scales:
        tws, ths = int(tw*s), int(th*s)
        if tws < 16 or ths < 16: continue
        if gray.shape[1] < tws or gray.shape[0] < ths: continue
        t2 = cv.resize(tgray, (tws, ths), interpolation=cv.INTER_LINEAR)
        res = cv.matchTemplate(gray, t2, cv.TM_CCOEFF_NORMED)
        _, maxval, _, maxloc = cv.minMaxLoc(res)
        if maxval > best_score:
            best_bbox, best_score = (maxloc[0], maxloc[1], tws, ths), float(maxval)
    return best_bbox, best_score
