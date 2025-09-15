# utils.py — geometry, histograms, face mask, tracker creation

from typing import Tuple, List
import numpy as np
import cv2 as cv

def create_tracker():
    if hasattr(cv, "legacy") and hasattr(cv.legacy, "TrackerCSRT_create"):
        return cv.legacy.TrackerCSRT_create()
    if hasattr(cv, "TrackerCSRT_create"):
        return cv.TrackerCSRT_create()
    raise RuntimeError("CSRT tracker not available in your OpenCV build.")

def bbox_center(b): x,y,w,h = b; return (x+w/2.0, y+h/2.0)

def clip_bbox(b, W, H):
    x, y, w, h = map(int, b)
    x2, y2 = x+w, y+h
    x = max(0, x); y = max(0, y)
    x2 = min(W, x2); y2 = min(H, y2)
    return (x, y, max(0, x2-x), max(0, y2-y))

def bbox_in_bounds(b, W, H, frac_ok=0.8):
    x,y,w,h = map(int, b)
    if w<=0 or h<=0: return "outside"
    bx = clip_bbox(b, W, H)
    _,_,wi,hi = bx
    area = w*h; inter = wi*hi
    if inter == 0: return "outside"
    return "inside" if inter >= frac_ok * area else "partial"

def poly_to_bbox(poly, W, H):
    xs = np.clip(poly[:,0], 0, W-1)
    ys = np.clip(poly[:,1], 0, H-1)
    x1, y1 = int(xs.min()), int(ys.min())
    x2, y2 = int(xs.max()), int(ys.max())
    return (x1, y1, max(0, x2-x1), max(0, y2-y1))

def IoU(a, b):
    ax,ay,aw,ah = map(int, a); bx,by,bw,bh = map(int, b)
    if aw<=0 or ah<=0 or bw<=0 or bh<=0: return 0.0
    ax2, ay2 = ax+aw, ay+ah; bx2, by2 = bx+bw, by+bh
    ix1, iy1 = max(ax,bx), max(ay,by)
    ix2, iy2 = min(ax2,bx2), min(ay2,by2)
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    inter = iw*ih
    union = aw*ah + bw*bh - inter
    return inter/union if union>0 else 0.0

def extract_template(frame, b, pad=6):
    H, W = frame.shape[:2]
    x, y, w, h = map(int, b)
    x = max(0, x - pad); y = max(0, y - pad)
    w = min(W - x, w + 2*pad); h = min(H - y, h + 2*pad)
    if w <= 0 or h <= 0: return None
    return frame[y:y+h, x:x+w].copy()

def make_hist(patch):
    hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)
    hist = cv.calcHist([hsv], [0,1], None, [30,32], [0,180, 0,256])
    return cv.normalize(hist, hist).copy()

def rects_intersect(a, b):
    ax, ay, aw, ah = map(int, a); bx, by, bw, bh = map(int, b)
    return not (ax+aw <= bx or bx+bw <= ax or ay+ah <= by or by+bh <= ay)

class FaceMasker:
    def __init__(self):
        self.cascade = cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.ok = not self.cascade.empty()
    def detect(self, gray):
        if not self.ok: return []
        return self.cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60,60))
