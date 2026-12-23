import cv2
import time
from ultralytics import YOLO

# Load eye and yawn detection YOLO model
eye_yawn_model = YOLO("F:/Intute.ai/yoloeyesyawn/eyesyawn.pt")

# Initialize webcam
cap = cv2.VideoCapture(0)  # 0 for default webcam

time.sleep(2)  # Allow camera to warm up

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run the eye and yawn YOLO model on the frame
    results = eye_yawn_model(frame)

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf[0].item()
            class_id = int(box.cls[0])
            class_name = eye_yawn_model.names[class_id]

            color = (0, 165, 255)  # Orange
            label = f"{class_name} ({conf:.2f})"

            # Draw bounding box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Show the output
    cv2.imshow("Eye & Yawn Detection", frame)

    # Exit loop when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
