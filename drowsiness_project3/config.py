"""Central configuration. Tune thresholds here, not inside the code."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"

# ---------------- Camera ----------------
CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540

# ---------------- YOLOv8 (face-level states) ----------------
YOLO_MODEL_PATH = BASE_DIR / "models" / "best.pt"
YOLO_CONF = 0.40
YOLO_IMGSZ = 640
YOLO_EVERY_N_FRAMES = 3
# all drowsy-related classes (used only to colour the boxes red)
YOLO_DROWSY_CLASSES = {"closed_eye", "yawning"}
# classes that trigger the alarm (yawn is NOT here: yawning has its own 3-yawn rule)
YOLO_ALARM_CLASSES = {"closed_eye"}
# class names that mean "yawning" (shows a WARNING only; the alarm uses the 3-yawn rule)
YOLO_YAWN_CLASSES = {"yawning", "yawn"}
YOLO_ALARM_SECONDS = 1.0         # must be seen continuously this long

# ---------------- Eye blinking ----------------
EAR_THRESHOLD = 0.21             # default; auto-adjusted after calibration
EAR_BASELINE_RATIO = 0.78        # closed-eye threshold = your open-eye EAR x this
EAR_CONSEC_FRAMES = 1            # frames below threshold to count as a blink
BLINK_ALARM_COUNT = 5            # ALARM when this many blinks ...
BLINK_WINDOW_SEC = 10            # ... happen within this many seconds
                                 # (set BLINK_WINDOW_SEC = 100000 to alarm on any 5 blinks)

# ---------------- Eye closure ----------------
MICROSLEEP_SECONDS = 1.5         # eyes closed longer than this = ALARM
PERCLOS_WINDOW_SEC = 60
PERCLOS_THRESHOLD = 0.25         # >25% of window with eyes closed = ALARM

# ---------------- Yawning ----------------
MAR_THRESHOLD = 0.50             # mouth wide open above this
YAWN_MIN_SECONDS = 5.0           # a yawn only counts if mouth stays open > 5 s
YAWN_ALARM_COUNT = 3             # ALARM after this many such yawns ...
YAWN_WINDOW_SEC = 300            # ... within this many seconds

# ---------------- Bending posture / head nod ----------------
CALIBRATION_FRAMES = 45
HEAD_PITCH_DELTA = 20            # degrees away from normal posture
HEAD_DOWN_SECONDS = 1.5          # ALARM if it lasts this long
NO_FACE_SECONDS = 2.0            # ALARM if face not visible this long

# ---------------- Alarm behaviour ----------------
ALARM_LATCH_SEC = 3.0            # one-off events (blinks / yawns) keep the alarm on this long
ALARM_COOLDOWN_SEC = 3.0         # minimum gap between beeps
