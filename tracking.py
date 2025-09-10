# detect_and_track_remote.py
import cv2 as cv
import numpy as np
import time
from collections import deque

# =================== USER SETTINGS ===================
VIDEO_SOURCE = 0            # 0 for webcam, or "path/to/video.mp4"
pixels_per_meter = 100.0    # <-- CALIBRATE: px per 1.0 meter on motion plane
min_motion_px = 2.5         # ignore tiny jitter for speed
smooth_N = 8                # moving average samples for speed smoothing

# Tracker <-> detector orchestration
detect_every = 12           # also run detector every N frames to correct drift
lost_to_out_frames = 10     # after N consecutive fails -> OUT_OF_FRAME

# ORB detector settings
orb_nfeatures = 1500
ratio_test = 0.75           # Lowe's ratio
min_good_matches = 25       # need at least this many good matches to try homography
ransac_reproj_thresh = 4.0  # px
min_inliers = 15
min_inlier_ratio = 0.40     # inliers / good_matches

# Appearance gating (avoid wrong objects)
hist_min_corr = 0.50        # HSV hist correlation threshold (0..1)
ar_tol = 0.6                # acceptable aspect-ratio band (symmetrically)
area_lo, area_hi = 0.35, 2.8  # area band vs original bbox area

# Fallback NCC template matching (multi-scale) if ORB fails
tm_scales = [0.75, 0.9, 1.0, 1.1, 1.25]
tm_accept = 0.68

update_tpl_every = 20       # refresh template/appearance while tracking (inside only)
# =====================================================

# ---------- Utilities ----------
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

# Face detector (mask faces during detection)
face_cascade = cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_frontalface_default.xml')
FACE_OK = not face_cascade.empty()

# ---------- ORB-based one-shot detector ----------
class OneShotDetector:
    def __init__(self, tpl_bgr):
        self.orb = cv.ORB_create(nfeatures=orb_nfeatures)
        self.bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=False)
        self.tpl_bgr = tpl_bgr
        self.tpl_gray = cv.cvtColor(tpl_bgr, cv.COLOR_BGR2GRAY)
        self.tpl_kp, self.tpl_des = self.orb.detectAndCompute(self.tpl_gray, None)
        h, w = self.tpl_gray.shape[:2]
        self.tpl_corners = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
        self.tpl_ar = w / max(1.0, h)
        self.tpl_area = w * h
        self.tpl_hist = make_hist(tpl_bgr)

    def detect(self, frame_bgr):
        H, W = frame_bgr.shape[:2]
        gray = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)
        faces = []
        if FACE_OK:
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60,60))

        # ORB features
        kp, des = self.orb.detectAndCompute(gray, None)
        if des is None or len(self.tpl_des) == 0:
            return None, 0.0, None  # nothing to match

        # KNN match + ratio test
        matches = self.bf.knnMatch(self.tpl_des, des, k=2)
        good = []
        for m, n in matches:
            if m.distance < ratio_test * n.distance:
                # discard if frame keypoint falls inside a face
                pt = kp[m.trainIdx].pt
                inside_face = False
                for (fx,fy,fw,fh) in faces:
                    if fx <= pt[0] <= fx+fw and fy <= pt[1] <= fy+fh:
                        inside_face = True
                        break
                if not inside_face:
                    good.append(m)

        if len(good) < min_good_matches:
            return None, 0.0, None

        # Homography via RANSAC
        src_pts = np.float32([ self.tpl_kp[m.queryIdx].pt for m in good ]).reshape(-1,1,2)
        dst_pts = np.float32([ kp[m.trainIdx].pt for m in good ]).reshape(-1,1,2)
        Hmat, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, ransac_reproj_thresh)
        if Hmat is None:
            return None, 0.0, None
        inliers = int(mask.sum())

        if inliers < min_inliers or inliers/len(good) < min_inlier_ratio:
            return None, 0.0, None

        # Project template corners
        proj = cv.perspectiveTransform(self.tpl_corners, Hmat).reshape(-1,2)
        bbox = poly_to_bbox(proj, W, H)

        # Appearance gating (aspect/area + HSV hist corr)
        x,y,w,h = bbox
        ar = (w / max(1.0, h))
        if not (self.tpl_ar * ar_tol <= ar <= self.tpl_ar / ar_tol):
            return None, 0.0, None
        area = w*h
        if not (area_lo*self.tpl_area <= area <= area_hi*self.tpl_area):
            return None, 0.0, None
        patch = frame_bgr[y:y+h, x:x+w]
        if patch.size == 0:
            return None, 0.0, None
        corr = float(cv.compareHist(self.tpl_hist, make_hist(patch), cv.HISTCMP_CORREL))
        if corr < hist_min_corr:
            return None, 0.0, None

        # Confidence proxy: blend inlier ratio and hist corr
        conf = 0.6*(inliers/len(good)) + 0.4*max(0.0, min(1.0, (corr+1)/2))
        return bbox, conf, proj

# ---------- Fallback template matching (NCC) ----------
def tm_search(frame_bgr, tpl_bgr):
    gray = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)
    tgray = cv.cvtColor(tpl_bgr, cv.COLOR_BGR2GRAY)
    th, tw = tgray.shape[:2]
    best = (None, 0.0)
    for s in tm_scales:
        tws, ths = int(tw*s), int(th*s)
        if tws < 16 or ths < 16: continue
        if gray.shape[1] < tws or gray.shape[0] < ths: continue
        t2 = cv.resize(tgray, (tws, ths), interpolation=cv.INTER_LINEAR)
        res = cv.matchTemplate(gray, t2, cv.TM_CCOEFF_NORMED)
        _, maxval, _, maxloc = cv.minMaxLoc(res)
        if maxval > best[1]:
            best = ((maxloc[0], maxloc[1], tws, ths), float(maxval))
    return best

# =================== MAIN ===================
cap = cv.VideoCapture(VIDEO_SOURCE)
ok, frame = cap.read()
if not ok: raise RuntimeError("Cannot read from VIDEO_SOURCE. Check camera/path.")

# Select the remote once
roi = cv.selectROI("Select your remote", frame, False, False)
cv.destroyWindow("Select your remote")
if sum(roi[2:]) == 0: raise RuntimeError("No ROI selected.")

# Build detector from the initial ROI (frozen canonical template)
tpl = extract_template(frame, roi, pad=0)
detector = OneShotDetector(tpl)

# Initialize tracker on that ROI
tracker = create_tracker()
tracker.init(frame, roi)

# Keep a *tracking* template that we can refresh slowly
track_templates = [tpl]
tpl_hist = make_hist(tpl)
tpl_ar   = roi[2] / max(1, roi[3])
tpl_area = roi[2] * roi[3]

prev_center = None
prev_time = time.perf_counter()
speeds_mps = deque(maxlen=smooth_N)

status = "TRACKING"
lost_frames = 0
frame_idx = 0
last_bbox = roi
last_poly = None

while True:
    ok, frame = cap.read()
    if not ok: break
    frame_idx += 1
    H, W = frame.shape[:2]

    now = time.perf_counter()
    dt = max(now - prev_time, 1e-6)
    prev_time = now

    ok_t, bbox = tracker.update(frame)

    # Periodically run detector even when tracking OK (correct drift)
    need_detect = (frame_idx % detect_every == 0) or (not ok_t)

    det_bbox = None; det_conf = 0.0; det_poly = None
    if need_detect:
        det_bbox, det_conf, det_poly = detector.detect(frame)

        # Fallback NCC if ORB failed
        if det_bbox is None:
            cand, score = tm_search(frame, track_templates[-1])
            # Face/appearance gating for fallback
            if cand is not None:
                x,y,w,h = cand
                ar = w / max(1.0, h)
                area = w*h
                patch = frame[y:y+h, x:x+w]
                corr = float(cv.compareHist(tpl_hist, make_hist(patch), cv.HISTCMP_CORREL)) if patch.size>0 else 0.0

                # Face reject
                faces = []
                if FACE_OK:
                    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(60,60))
                face_ok = not any(rects_intersect(cand, f) for f in faces)

                if score >= tm_accept and face_ok and (tpl_ar*ar_tol <= ar <= tpl_ar/ar_tol) and (area_lo*tpl_area <= area <= area_hi*tpl_area) and (corr >= hist_min_corr):
                    det_bbox, det_conf = cand, 0.5*(score) + 0.5*((corr+1)/2)

    # Decide what to trust
    if ok_t:
        inb = bbox_in_bounds(bbox, W, H)
        # If we also detected and it disagrees too much, snap to detector
        if det_bbox is not None and IoU(bbox, det_bbox) < 0.25 and det_conf >= 0.5:
            tracker = create_tracker()
            tracker.init(frame, det_bbox)
            bbox = det_bbox
            status = "CORRECTED"
            prev_center = None
            speeds_mps.clear()
        else:
            status = "LEAVING" if inb == "partial" else "TRACKING"
        last_bbox = bbox
    else:
        # Lost: if detector has something, reinit; else count lost frames
        if det_bbox is not None:
            tracker = create_tracker()
            tracker.init(frame, det_bbox)
            last_bbox = det_bbox
            status = "REACQUIRED"
            lost_frames = 0
            prev_center = None
            speeds_mps.clear()
        else:
            lost_frames += 1
            status = "OUT_OF_FRAME" if lost_frames >= lost_to_out_frames else "SEARCHING"

    # Draw & speed
    if last_bbox is not None:
        x,y,w,h = map(int, last_bbox)
        cx, cy = bbox_center(last_bbox)
        cv.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv.circle(frame, (int(cx), int(cy)), 3, (0,255,0), -1)

        inb = bbox_in_bounds(last_bbox, W, H)
        if inb == "inside" and status in ("TRACKING","LEAVING","CORRECTED","REACQUIRED") and prev_center is not None:
            dx = cx - prev_center[0]
            dy = cy - prev_center[1]
            dist_px = float(np.hypot(dx, dy))
            if dist_px >= min_motion_px:
                v_mps = (dist_px / pixels_per_meter) / dt
                speeds_mps.append(v_mps)
        prev_center = (cx, cy)

    # Visualize detector polygon if available
    if det_poly is not None:
        poly = det_poly.astype(int).reshape(-1,1,2)
        cv.polylines(frame, [poly], True, (255,255,0), 2)

    # Refresh tracking template slowly when inside (reduces drift)
    if status in ("TRACKING","LEAVING") and frame_idx % update_tpl_every == 0 and bbox_in_bounds(last_bbox, W, H) == "inside":
        tpatch = extract_template(frame, last_bbox, pad=0)
        if tpatch is not None and tpatch.size>0:
            track_templates.append(tpatch)
            track_templates = track_templates[-3:]
            tpl_hist = make_hist(track_templates[-1])
            tpl_ar = last_bbox[2] / max(1, last_bbox[3])
            tpl_area = last_bbox[2] * last_bbox[3]

    # Overlays
    if len(speeds_mps) > 0 and status not in ("OUT_OF_FRAME","SEARCHING"):
        v_avg = float(np.mean(speeds_mps))
        v_kmh = v_avg * 3.6
        cv.putText(frame, f"Speed: {v_avg:5.2f} m/s ({v_kmh:5.1f} km/h)", (20,40),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    else:
        cv.putText(frame, "Speed: --", (20,40), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)

    col = (0,0,255) if "OUT" in status else (255,255,0)
    cv.putText(frame, f"Status: {status}", (20,75), cv.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
    if FACE_OK:
        cv.putText(frame, "Face-masking ON", (20,105), cv.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)

    cv.imshow("Detect + Track (remote)", frame)
    key = cv.waitKey(1) & 0xFF
    if key in (27, ord('q')): break
    if key == ord('r'):
        roi = cv.selectROI("Reselect remote", frame, False, False)
        cv.destroyWindow("Reselect remote")
        if sum(roi[2:]) > 0:
            tpl = extract_template(frame, roi, pad=0)
            detector = OneShotDetector(tpl)
            tracker = create_tracker(); tracker.init(frame, roi)
            track_templates = [tpl]; tpl_hist = make_hist(tpl)
            tpl_ar = roi[2] / max(1, roi[3]); tpl_area = roi[2] * roi[3]
            speeds_mps.clear(); prev_center = None; lost_frames = 0
            status = "TRACKING"

cap.release()
cv.destroyAllWindows()
