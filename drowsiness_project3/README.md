# Driver Drowsiness Monitoring (YOLOv8s + MediaPipe)

Detects: eye blinks / eye closure, yawning, bending posture (head nod), drowsy face.

1. `python -m venv venv` then `venv\Scripts\activate`
2. `pip install -r requirements.txt`
3. `python main.py`   (works immediately with MediaPipe; YOLO joins once models/best.pt exists)
4. Train YOLO: put dataset in dataset/, run `python train.py` (GPU), copy best.pt to models/
