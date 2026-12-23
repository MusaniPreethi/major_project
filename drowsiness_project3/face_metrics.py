"""MediaPipe Face Mesh -> EAR (blink), MAR (yawn), head pose (posture)."""
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

# MediaPipe landmark indices
RIGHT_EYE = [33, 160, 158, 133, 153, 144]    # p1..p6 (person's right eye)
LEFT_EYE = [362, 385, 387, 263, 373, 380]    # p1..p6 (person's left eye)
MOUTH = {"top": 13, "bottom": 14, "left": 78, "right": 308,
         "u1": 82, "l1": 87, "u2": 312, "l2": 317}

# nose, chin, eye outer corners, mouth corners
POSE_IDS = [1, 152, 33, 263, 61, 291]
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0),
], dtype=np.float64)


@dataclass
class FaceMetrics:
    ear: float
    mar: float
    pitch: float
    yaw: float
    roll: float
    points: np.ndarray          # (468, 2) pixel coordinates


def _dist(a, b):
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio(e):
    """EAR = (|p2-p6| + |p3-p5|) / (2*|p1-p4|)"""
    return (_dist(e[1], e[5]) + _dist(e[2], e[4])) / (2.0 * _dist(e[0], e[3]) + 1e-6)


def mouth_aspect_ratio(p):
    m = MOUTH
    vertical = _dist(p[m["u1"]], p[m["l1"]]) + _dist(p[m["top"]], p[m["bottom"]]) + _dist(p[m["u2"]], p[m["l2"]])
    horizontal = _dist(p[m["left"]], p[m["right"]])
    return vertical / (3.0 * horizontal + 1e-6)


def head_pose(points, w, h):
    """Return pitch, yaw, roll in degrees (folded to [-90, 90])."""
    image_pts = np.array([points[i] for i in POSE_IDS], dtype=np.float64)
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS, image_pts, cam, np.zeros((4, 1)),
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0, 0.0
    rot, _ = cv2.Rodrigues(rvec)
    proj = np.hstack((rot, tvec))
    euler = cv2.decomposeProjectionMatrix(proj)[6].flatten()
    out = []
    for a in euler[:3]:
        a = (a + 180) % 360 - 180
        if a > 90:
            a -= 180
        elif a < -90:
            a += 180
        out.append(float(a))
    return out[0], out[1], out[2]


class FaceAnalyzer:
    def __init__(self):
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def process(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        res = self.mesh.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            return None
        lm = res.multi_face_landmarks[0].landmark
        pts = np.array([(p.x * w, p.y * h) for p in lm], dtype=np.float64)
        ear = (eye_aspect_ratio(pts[LEFT_EYE]) + eye_aspect_ratio(pts[RIGHT_EYE])) / 2.0
        mar = mouth_aspect_ratio(pts)
        pitch, yaw, roll = head_pose(pts, w, h)
        return FaceMetrics(ear, mar, pitch, yaw, roll, pts)
