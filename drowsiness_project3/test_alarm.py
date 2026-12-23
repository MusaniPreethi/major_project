"""Run this first to check that your PC can play the alarm sound:
    python test_alarm.py
"""
from alert import play_alarm_sound

print("Playing alarm sound... (turn your volume up)")
play_alarm_sound()
print("Done. If you heard nothing, check Windows volume / output device.")
