"""YOLOv8s wrapper: detects face-level drowsiness states in a frame."""
from pathlib import Path

from ultralytics import YOLO


class YoloDetector:
    def __init__(self, model_path, conf=0.4, imgsz=640):
        self.conf, self.imgsz = conf, imgsz
        self.available = Path(model_path).exists()
        self.model = YOLO(str(model_path)) if self.available else None
        if not self.available:
            print(f"[WARN] {model_path} not found -> running with MediaPipe only. "
                  "Train YOLO and copy best.pt into models/ to enable it.")

    def detect(self, frame):
        """Return list of (class_name, confidence, (x1, y1, x2, y2))."""
        if not self.available:
            return []
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        dets = []
        for b in r.boxes:
            name = self.model.names[int(b.cls[0])]
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            dets.append((name, float(b.conf[0]), (x1, y1, x2, y2)))
        return dets
