import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ==========================================
# Load Trained Model
# ==========================================

model = load_model("../models/final_model.keras")

# ==========================================
# Gender Labels
# ==========================================

gender_labels = ["Male", "Female"]

# ==========================================
# Load Face Detector
# ==========================================

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    print("Error: Could not load Haar Cascade.")
    exit()

# ==========================================
# Open Webcam
# ==========================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Press 'Q' to Quit")

# ==========================================
# Webcam Loop
# ==========================================

while True:

    ret, frame = camera.read()

    if not ret:
        break

    display = frame.copy()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50)
    )

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        face = cv2.resize(face, (128, 128))

        face = face.astype(np.float32) / 255.0

        face = np.expand_dims(face, axis=0)

        age_pred, gender_pred = model.predict(face, verbose=0)

        # Version 1 (Age is NOT normalized)
        predicted_age = int(age_pred[0][0])

        predicted_gender = gender_labels[np.argmax(gender_pred)]

        # Draw Rectangle
        cv2.rectangle(
            display,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Display Prediction
        cv2.putText(
            display,
            f"{predicted_gender}, {predicted_age}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Real-Time Age & Gender Detection", display)

    # Press Q to Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==========================================
# Release Resources
# ==========================================

camera.release()

cv2.destroyAllWindows()