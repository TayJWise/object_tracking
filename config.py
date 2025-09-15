# config.py — user-tunable settings

VIDEO_SOURCE = 0            # 0 for webcam, or "path/to/video.mp4"
pixels_per_meter = 100.0    # CALIBRATE: px per 1.0 meter on motion plane
min_motion_px = 2.5         # ignore tiny jitter for speed
smooth_N = 8                # moving average samples for speed smoothing

# Tracker <-> detector orchestration
detect_every = 12           # run detector every N frames to correct drift
lost_to_out_frames = 10     # after N consecutive fails -> OUT_OF_FRAME

# ORB detector settings
orb_nfeatures = 1500
ratio_test = 0.75           # Lowe's ratio
min_good_matches = 25       # min good matches to try homography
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

update_tpl_every = 20       # refresh tracking template while tracking (inside only)
