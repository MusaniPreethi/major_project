"""Real-time Driver Drowsiness Monitoring System.

Usage:
    python main.py                 # webcam
    python main.py --source video.mp4
Keys: q = quit, r = recalibrate posture
"""
import argparse
import time

import cv2

import config as C
from alert import AlertManager
from face_metrics import FaceAnalyzer, LEFT_EYE, RIGHT_EYE
from monitor import DrowsinessMonitor
from yolo_detector import YoloDetector

COLORS = {"OK": (0, 180, 0), "WARNING": (0, 165, 255), "DANGER": (0, 0, 255)}


def draw_panel(frame, s, fps):
    h, w = frame.shape[:2]
    col = COLORS[s.level]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (400, 250), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    lines = [
        f"EAR: {s.ear:.2f} (closed<{s.ear_threshold:.2f})  MAR: {s.mar:.2f} (open>{C.MAR_THRESHOLD:.2f})",
        f"Blinks total: {s.total_blinks}",
        f"Blinks in {C.BLINK_WINDOW_SEC}s: {s.blinks_in_window}/{C.BLINK_ALARM_COUNT}",
        f"Eyes closed: {s.eyes_closed_for:.1f}s   PERCLOS: {s.perclos*100:.0f}%",
        f"Yawn open: {s.mouth_open_for:.1f}s   Yawns: {s.yawns_recent}/{C.YAWN_ALARM_COUNT}",
        f"Head tilt: {s.pitch_delta:+.0f} deg  ({s.head_down_for:.1f}s)",
        f"FPS: {fps:.0f}",
    ]
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (10, 25 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(frame, "CALIBRATING - sit upright, look ahead" if s.calibrating else "", (10, 215),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    if not s.face_found:
        cv2.putText(frame, "FACE NOT DETECTED - check light / camera", (10, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    cv2.rectangle(frame, (0, h - 50), (w, h), col, -1)
    msg = {"OK": "DRIVER ALERT", "WARNING": "WARNING: " + ", ".join(s.reasons),
           "DANGER": "DROWSY! WAKE UP! " + ", ".join(s.reasons)}[s.level]
    cv2.putText(frame, msg[:90], (10, h - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if s.level == "DANGER":
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), col, 10)


def draw_face(frame, m):
    if m is None:
        return
    for idx in LEFT_EYE + RIGHT_EYE:
        x, y = m.points[idx]
        cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 255), -1)
    for idx in (13, 14, 78, 308):
        x, y = m.points[idx]
        cv2.circle(frame, (int(x), int(y)), 2, (255, 0, 255), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(C.CAMERA_INDEX))
    args = ap.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.FRAME_HEIGHT)

    face = FaceAnalyzer()
    yolo = YoloDetector(C.YOLO_MODEL_PATH, C.YOLO_CONF, C.YOLO_IMGSZ)
    monitor = DrowsinessMonitor()
    alerts = AlertManager()

    frame_id, dets, prev = 0, [], time.time()
    fps = 0.0
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1) if isinstance(source, int) else frame
        now = time.time()

        metrics = face.process(frame)
        if frame_id % C.YOLO_EVERY_N_FRAMES == 0:
            dets = yolo.detect(frame)
        labels = {d[0] for d in dets}

        state = monitor.update(metrics, labels, now)
        alerts.handle(state, frame)

        for name, conf, (x1, y1, x2, y2) in dets:
            c = (0, 0, 255) if name in C.YOLO_DROWSY_CLASSES else (0, 200, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
            cv2.putText(frame, f"{name} {conf:.2f}", (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
        draw_face(frame, metrics)

        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
        prev = now
        draw_panel(frame, state, fps)
        cv2.imshow("Driver Drowsiness Monitoring System", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            monitor.reset()
        frame_id += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Session summary: blinks={monitor.total_blinks}, danger alerts={alerts.danger_events}, "
          f"log -> {alerts.csv_path}")


if __name__ == "__main__":
    main()
