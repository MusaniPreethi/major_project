"""Alarm sound, CSV event log and snapshots."""
import csv
import math
import struct
import threading
import time
import wave
from datetime import datetime

import cv2

import config as C

WAV_PATH = C.LOG_DIR / "alarm.wav"


def _make_wav(path):
    """Generate a loud 3-beep alarm sound file (no external audio file needed)."""
    rate = 22050
    frames = bytearray()
    for i in range(int(rate * 1.2)):
        t = i / rate
        on = (t % 0.4) < 0.3
        frames += struct.pack("<h", int(30000 * math.sin(2 * math.pi * 1800 * t)) if on else 0)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))


def play_alarm_sound():
    """Try several ways to make sound, so at least one works."""
    C.LOG_DIR.mkdir(exist_ok=True)
    if not WAV_PATH.exists():
        _make_wav(WAV_PATH)
    try:
        import winsound
    except ImportError:                       # Mac / Linux
        print("\a\a\a", end="", flush=True)
        return
    try:
        winsound.PlaySound(str(WAV_PATH), winsound.SND_FILENAME)
        return
    except Exception as e:
        print("[sound] PlaySound failed:", e)
    try:
        for _ in range(3):
            winsound.Beep(2000, 350)
        return
    except Exception as e:
        print("[sound] Beep failed:", e)
    try:
        winsound.MessageBeep(winsound.MB_ICONHAND)
    except Exception as e:
        print("[sound] MessageBeep failed:", e)


class AlertManager:
    def __init__(self):
        C.LOG_DIR.mkdir(exist_ok=True)
        (C.LOG_DIR / "snapshots").mkdir(exist_ok=True)
        self.csv_path = C.LOG_DIR / "alarm_events.csv"
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="") as f:
                csv.writer(f).writerow(["timestamp", "level", "reasons", "total_blinks",
                                        "ear", "mar", "pitch_delta"])
        self.last_key = ("OK", ())
        self.last_alarm = 0.0
        self.busy = False
        self.danger_events = 0

    def handle(self, s, frame):
        now = time.time()
        key = (s.level, tuple(s.reasons))
        if key != self.last_key:
            if s.level != "OK":
                self._log(s)
            if s.level == "DANGER":
                self.danger_events += 1
            self.last_key = key
        if s.level == "DANGER" and now - self.last_alarm > C.ALARM_COOLDOWN_SEC:
            self.last_alarm = now
            print(f"[ALARM] {', '.join(s.reasons)}")
            self._beep()
            name = datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
            cv2.imwrite(str(C.LOG_DIR / "snapshots" / name), frame)

    def _log(self, s):
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"), s.level,
                                    "; ".join(s.reasons), s.total_blinks, round(s.ear, 3),
                                    round(s.mar, 3), round(s.pitch_delta, 1)])

    def _beep(self):
        if self.busy:
            return
        self.busy = True

        def run():
            try:
                play_alarm_sound()
            finally:
                self.busy = False

        threading.Thread(target=run, daemon=True).start()
