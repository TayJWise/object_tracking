# detector.py — ORB-based one-shot detector class

from typing import Tuple, Optional, List
import numpy as np
import cv2 as cv
from utils import make_hist, poly_to_bbox, rects_intersect, FaceMasker
import config as C

class OneShotDetector:
    def __init__(self, tpl_bgr):
        self.orb = cv.ORB_create(nfeatures=C.orb_nfeatures)
        self.bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=False)
        self.tpl_bgr = tpl_bgr.copy()
        self.tpl_gray = cv.cvtColor(tpl_bgr, cv.COLOR_BGR2GRAY)
        self.tpl_kp, self.tpl_des = self.orb.detectAndCompute(self.tpl_gray, None)
        h, w = self.tpl_gray.shape[:2]
        self.tpl_corners = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
        self.tpl_ar = w / max(1.0, h)
        self.tpl_area = w * h
        self.tpl_hist = make_hist(tpl_bgr)
        self.face_masker = FaceMasker()

    def detect(self, frame_bgr):
        H, W = frame_bgr.shape[:2]
        gray = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)
        faces = self.face_masker.detect(gray) if self.face_masker.ok else []

        # ORB features
        kp, des = self.orb.detectAndCompute(gray, None)
        if des is None or self.tpl_des is None or len(self.tpl_des)==0:
            return None, 0.0, None

        # KNN + ratio test
        matches = self.bf.knnMatch(self.tpl_des, des, k=2)
        good = []
        for m_n in matches:
            if len(m_n) < 2: continue
            m, n = m_n
            if m.distance < C.ratio_test * n.distance:
                pt = kp[m.trainIdx].pt
                inside_face = any(fx <= pt[0] <= fx+fw and fy <= pt[1] <= fy+fh for (fx,fy,fw,fh) in faces)
                if not inside_face:
                    good.append(m)

        if len(good) < C.min_good_matches:
            return None, 0.0, None

        # Homography via RANSAC
        src_pts = np.float32([ self.tpl_kp[m.queryIdx].pt for m in good ]).reshape(-1,1,2)
        dst_pts = np.float32([ kp[m.trainIdx].pt for m in good ]).reshape(-1,1,2)
        Hmat, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, C.ransac_reproj_thresh)
        if Hmat is None: return None, 0.0, None
        inliers = int(mask.sum())
        if inliers < C.min_inliers or inliers/len(good) < C.min_inlier_ratio:
            return None, 0.0, None

        proj = cv.perspectiveTransform(self.tpl_corners, Hmat).reshape(-1,2)
        bbox = poly_to_bbox(proj, W, H)

        x,y,w,h = bbox
        ar = (w / max(1.0, h))
        if not (self.tpl_ar * C.ar_tol <= ar <= self.tpl_ar / C.ar_tol):
            return None, 0.0, None
        area = w*h
        if not (C.area_lo*self.tpl_area <= area <= C.area_hi*self.tpl_area):
            return None, 0.0, None

        patch = frame_bgr[y:y+h, x:x+w]
        if patch.size == 0: return None, 0.0, None
        corr = float(cv.compareHist(self.tpl_hist, make_hist(patch), cv.HISTCMP_CORREL))
        if corr < C.hist_min_corr: return None, 0.0, None

        conf = 0.6*(inliers/len(good)) + 0.4*max(0.0, min(1.0, (corr+1)/2))
        return bbox, conf, proj
