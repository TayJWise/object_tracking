# app.py — orchestrates capture, detection, tracking, overlays

import time
import numpy as np
import cv2 as cv

import config as C
from utils import (
    create_tracker, bbox_center, bbox_in_bounds, extract_template,
    make_hist, IoU, rects_intersect
)
from detector import OneShotDetector
from matcher import tm_search
from speed import SpeedEstimator

class TrackerApp:
    def __init__(self):
        self.cap = cv.VideoCapture(C.VIDEO_SOURCE)
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Cannot read from VIDEO_SOURCE. Check camera/path.")
        self.frame = frame
        self.roi = self._select_roi(frame)
        self.tpl = extract_template(frame, self.roi, pad=0)
        self.detector = OneShotDetector(self.tpl)
        self.tracker = create_tracker()
        self.tracker.init(frame, self.roi)

        self.track_templates = [self.tpl]
        self.tpl_hist = make_hist(self.tpl)
        self.tpl_ar = self.roi[2] / max(1, self.roi[3])
        self.tpl_area = self.roi[2] * self.roi[3]

        self.prev_center = None
        self.prev_time = time.perf_counter()
        self.speed_est = SpeedEstimator(N=C.smooth_N)

        self.status = "TRACKING"
        self.lost_frames = 0
        self.frame_idx = 0
        self.last_bbox = self.roi
        self.last_poly = None

    def _select_roi(self, frame):
        roi = cv.selectROI("Select your remote", frame, False, False)
        cv.destroyWindow("Select your remote")
        if sum(roi[2:]) == 0:
            raise RuntimeError("No ROI selected.")
        return tuple(map(int, roi))

    def run(self):
        while True:
            ok, frame = self.cap.read()
            if not ok: break
            self.frame_idx += 1
            H, W = frame.shape[:2]

            now = time.perf_counter()
            dt = max(now - self.prev_time, 1e-6)
            self.prev_time = now

            ok_t, bbox = self.tracker.update(frame)
            need_detect = (self.frame_idx % C.detect_every == 0) or (not ok_t)

            det_bbox, det_conf, det_poly = None, 0.0, None
            if need_detect:
                det_bbox, det_conf, det_poly = self.detector.detect(frame)
                if det_bbox is None:
                    cand, score = tm_search(frame, self.track_templates[-1])
                    if cand is not None:
                        x,y,w,h = cand
                        ar = w / max(1.0, h)
                        area = w*h
                        patch = frame[y:y+h, x:x+w]
                        corr = float(cv.compareHist(self.tpl_hist, make_hist(patch), cv.HISTCMP_CORREL)) if patch.size>0 else 0.0
                        face_ok = True  # face check handled in detector; NCC gets simple gating
                        if (score >= C.tm_accept and face_ok and
                            (self.tpl_ar*C.ar_tol <= ar <= self.tpl_ar/C.ar_tol) and
                            (C.area_lo*self.tpl_area <= area <= C.area_hi*self.tpl_area) and
                            (corr >= C.hist_min_corr)):
                            det_bbox, det_conf = cand, 0.5*(score) + 0.5*((corr+1)/2)

            # Fuse tracker & detector
            if ok_t:
                inb = bbox_in_bounds(bbox, W, H)
                if det_bbox is not None and IoU(bbox, det_bbox) < 0.25 and det_conf >= 0.5:
                    self.tracker = create_tracker()
                    self.tracker.init(frame, det_bbox)
                    bbox = det_bbox
                    self.status = "CORRECTED"
                    self.prev_center = None
                    self.speed_est = SpeedEstimator(N=C.smooth_N)
                else:
                    self.status = "LEAVING" if inb == "partial" else "TRACKING"
                self.last_bbox = bbox
            else:
                if det_bbox is not None:
                    self.tracker = create_tracker()
                    self.tracker.init(frame, det_bbox)
                    self.last_bbox = det_bbox
                    self.status = "REACQUIRED"
                    self.lost_frames = 0
                    self.prev_center = None
                    self.speed_est = SpeedEstimator(N=C.smooth_N)
                else:
                    self.lost_frames += 1
                    self.status = "OUT_OF_FRAME" if self.lost_frames >= C.lost_to_out_frames else "SEARCHING"

            # Draw & speed
            if self.last_bbox is not None:
                x,y,w,h = map(int, self.last_bbox)
                cx, cy = bbox_center(self.last_bbox)
                cv.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
                cv.circle(frame, (int(cx), int(cy)), 3, (0,255,0), -1)

                inb = bbox_in_bounds(self.last_bbox, W, H)
                if inb == "inside" and self.status in ("TRACKING","LEAVING","CORRECTED","REACQUIRED") and self.prev_center is not None:
                    dx = cx - self.prev_center[0]
                    dy = cy - self.prev_center[1]
                    dist_px = float(np.hypot(dx, dy))
                    if dist_px >= C.min_motion_px:
                        v_mps = (dist_px / C.pixels_per_meter) / dt
                        self.speed_est.add(v_mps)
                self.prev_center = (cx, cy)

            if det_poly is not None:
                poly = np.array(det_poly, dtype=int).reshape(-1,1,2)
                cv.polylines(frame, [poly], True, (255,255,0), 2)

            if self.status in ("TRACKING","LEAVING","CORRECTED","REACQUIRED"):
                v_avg = self.speed_est.avg()
                if v_avg is not None:
                    v_kmh = v_avg * 3.6
                    cv.putText(frame, f"Speed: {v_avg:5.2f} m/s ({v_kmh:5.1f} km/h)", (20,40),
                               cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
                else:
                    cv.putText(frame, "Speed: --", (20,40), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)
            else:
                cv.putText(frame, "Speed: --", (20,40), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)

            col = (0,0,255) if "OUT" in self.status else (255,255,0)
            cv.putText(frame, f"Status: {self.status}", (20,75), cv.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
            cv.putText(frame, "Press 'r' to reselect ROI, 'q' or ESC to quit", (20,105),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)

            cv.imshow("Detect + Track (remote)", frame)
            key = cv.waitKey(1) & 0xFF
            if key in (27, ord('q')): break
            if key == ord('r'):
                self.roi = self._select_roi(frame)
                self.tpl = extract_template(frame, self.roi, pad=0)
                self.detector = OneShotDetector(self.tpl)
                self.tracker = create_tracker(); self.tracker.init(frame, self.roi)
                self.track_templates = [self.tpl]
                self.tpl_hist = make_hist(self.tpl)
                self.tpl_ar = self.roi[2] / max(1, self.roi[3])
                self.tpl_area = self.roi[2] * self.roi[3]
                self.speed_est = SpeedEstimator(N=C.smooth_N)
                self.prev_center = None; self.lost_frames = 0
                self.status = "TRACKING"

            # Refresh tracking template slowly when inside (reduces drift)
            if (self.status in ("TRACKING","LEAVING")
                and self.frame_idx % C.update_tpl_every == 0
                and bbox_in_bounds(self.last_bbox, W, H) == "inside"):
                tpatch = extract_template(frame, self.last_bbox, pad=0)
                if tpatch is not None and tpatch.size>0:
                    self.track_templates.append(tpatch)
                    self.track_templates = self.track_templates[-3:]
                    self.tpl_hist = make_hist(self.track_templates[-1])
                    self.tpl_ar = self.last_bbox[2] / max(1, self.last_bbox[3])
                    self.tpl_area = self.last_bbox[2] * self.last_bbox[3]

        self.cap.release()
        cv.destroyAllWindows()
