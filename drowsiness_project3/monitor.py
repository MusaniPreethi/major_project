"""Alarm rules: turns per-frame measurements into time-based drowsiness alarms.

ALARM rules (level DANGER):
  1. 5 blinks within BLINK_WINDOW_SEC
  2. 3 yawns, each with mouth open > 5 s
  3. eyes closed >= MICROSLEEP_SECONDS (microsleep)
  4. PERCLOS above threshold (eyes closed too much of the last minute)
  5. head nodding / bent posture for HEAD_DOWN_SECONDS
  6. face not visible for NO_FACE_SECONDS
  7. YOLO sees eyes_closed / heavy_eyes / bent_neck / drowsy_face for YOLO_ALARM_SECONDS
WARNING (no alarm): yawn in progress, short eye closure, head tilting.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

import config as C


@dataclass
class DriverState:
    face_found: bool = False
    calibrating: bool = True
    ear: float = 0.0
    ear_threshold: float = 0.0
    mar: float = 0.0
    pitch_delta: float = 0.0
    eyes_closed_for: float = 0.0
    total_blinks: int = 0
    blinks_in_window: int = 0
    perclos: float = 0.0
    mouth_open_for: float = 0.0
    yawning: bool = False
    yawns_recent: int = 0
    head_down_for: float = 0.0
    no_face_for: float = 0.0
    yolo_labels: set = field(default_factory=set)
    level: str = "OK"            # OK | WARNING | DANGER
    reasons: list = field(default_factory=list)


class DrowsinessMonitor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.closed_frames = 0
        self.eye_closed_since = None
        self.total_blinks = 0
        self.blink_burst = deque()
        self.eye_samples = deque()
        self.mouth_open_since = None
        self.yawn_counted = False
        self.yawn_times = deque()
        self.head_down_since = None
        self.no_face_since = None
        self.yolo_since = None
        self.baseline_samples = []
        self.pitch_baseline = None
        self.ear_samples = []
        self.ear_threshold = C.EAR_THRESHOLD
        self.latched = {}                    # one-off alarm reason -> expiry time

    def _latch(self, reason, now):
        self.latched[reason] = now + C.ALARM_LATCH_SEC

    # ------------------------------------------------------------------
    def update(self, m, yolo_labels, now):
        yolo_labels = set(yolo_labels)
        s = DriverState(yolo_labels=yolo_labels, total_blinks=self.total_blinks)
        s.calibrating = self.pitch_baseline is None

        # YOLO must be seen continuously to count (avoids flicker false alarms)
        if yolo_labels & C.YOLO_ALARM_CLASSES:
            if self.yolo_since is None:
                self.yolo_since = now
        else:
            self.yolo_since = None
        yolo_for = (now - self.yolo_since) if self.yolo_since else 0.0

        if m is None:                         # no face visible
            if self.no_face_since is None:
                self.no_face_since = now
            s.no_face_for = now - self.no_face_since
            self.eye_closed_since, self.closed_frames = None, 0
            self.head_down_since = None
            self.mouth_open_since, self.yawn_counted = None, False
            return self._decide(s, now, yolo_for)

        s.face_found = True
        self.no_face_since = None
        s.ear, s.mar = m.ear, m.mar
        s.ear_threshold = self.ear_threshold

        # ---- eyes: blinks, closure, PERCLOS ----
        closed = m.ear < self.ear_threshold
        self.eye_samples.append((now, closed))
        while self.eye_samples and now - self.eye_samples[0][0] > C.PERCLOS_WINDOW_SEC:
            self.eye_samples.popleft()
        if closed:
            self.closed_frames += 1
            if self.eye_closed_since is None:
                self.eye_closed_since = now
        else:
            if (self.closed_frames >= C.EAR_CONSEC_FRAMES and self.eye_closed_since is not None
                    and now - self.eye_closed_since < C.MICROSLEEP_SECONDS):
                self.total_blinks += 1
                self.blink_burst.append(now)
            self.closed_frames, self.eye_closed_since = 0, None
        while self.blink_burst and now - self.blink_burst[0] > C.BLINK_WINDOW_SEC:
            self.blink_burst.popleft()
        if len(self.blink_burst) >= C.BLINK_ALARM_COUNT:
            self._latch(f"{C.BLINK_ALARM_COUNT} blinks - eye fatigue", now)
            self.blink_burst.clear()
        s.total_blinks = self.total_blinks
        s.blinks_in_window = len(self.blink_burst)
        s.eyes_closed_for = (now - self.eye_closed_since) if self.eye_closed_since else 0.0
        if self.eye_samples and now - self.eye_samples[0][0] > 10:
            s.perclos = sum(c for _, c in self.eye_samples) / len(self.eye_samples)

        # ---- yawning: only mouth-open > YAWN_MIN_SECONDS counts ----
        if m.mar > C.MAR_THRESHOLD:
            if self.mouth_open_since is None:
                self.mouth_open_since = now
            s.mouth_open_for = now - self.mouth_open_since
            s.yawning = s.mouth_open_for >= C.YAWN_MIN_SECONDS
            if s.yawning and not self.yawn_counted:
                self.yawn_times.append(now)
                self.yawn_counted = True
        else:
            self.mouth_open_since, self.yawn_counted = None, False
        while self.yawn_times and now - self.yawn_times[0] > C.YAWN_WINDOW_SEC:
            self.yawn_times.popleft()
        if len(self.yawn_times) >= C.YAWN_ALARM_COUNT:
            self._latch(f"{C.YAWN_ALARM_COUNT} yawns - fatigue", now)
            self.yawn_times.clear()
        s.yawns_recent = len(self.yawn_times)

        # ---- posture: calibrate, then watch pitch change ----
        if self.pitch_baseline is None:
            self.baseline_samples.append(m.pitch)
            self.ear_samples.append(m.ear)
            if len(self.baseline_samples) >= C.CALIBRATION_FRAMES:
                self.pitch_baseline = float(np.median(self.baseline_samples))
                open_ear = float(np.median(self.ear_samples))
                self.ear_threshold = float(min(max(open_ear * C.EAR_BASELINE_RATIO, 0.12), 0.30))
            return self._decide(s, now, yolo_for)
        s.calibrating = False
        s.pitch_delta = m.pitch - self.pitch_baseline
        if abs(s.pitch_delta) > C.HEAD_PITCH_DELTA:
            if self.head_down_since is None:
                self.head_down_since = now
            s.head_down_for = now - self.head_down_since
        else:
            self.head_down_since = None
        return self._decide(s, now, yolo_for)

    # ------------------------------------------------------------------
    def _decide(self, s, now, yolo_for):
        alarms, warns = [], []

        if s.eyes_closed_for >= C.MICROSLEEP_SECONDS:
            alarms.append("Eyes closed (microsleep)")
        elif s.eyes_closed_for >= 0.5:
            warns.append("Eyes closing")
        if s.perclos > C.PERCLOS_THRESHOLD:
            alarms.append("Frequent eye closure (PERCLOS)")
        if s.head_down_for >= C.HEAD_DOWN_SECONDS:
            alarms.append("Head nodding / bent posture")
        elif s.head_down_for > 0:
            warns.append("Head tilting")
        if s.no_face_for >= C.NO_FACE_SECONDS:
            alarms.append("Driver face not visible")
        if yolo_for >= C.YOLO_ALARM_SECONDS:
            alarms.append("YOLO: " + ", ".join(sorted(s.yolo_labels & C.YOLO_ALARM_CLASSES)))
        if s.mouth_open_for >= 1.0 or (s.yolo_labels & C.YOLO_YAWN_CLASSES):
            warns.append("Yawning")

        for reason, until in list(self.latched.items()):      # blink / yawn events
            if now < until:
                alarms.append(reason)
            else:
                del self.latched[reason]

        s.reasons = alarms or warns
        s.level = "DANGER" if alarms else "WARNING" if warns else "OK"
        return s
