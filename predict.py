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

# ==========================================
# Read Test Image
# ==========================================

image_path = "../test_images/person1.jpg"

image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found!")
    exit()

display = image.copy()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# ==========================================
# Detect Faces
# ==========================================

faces = face_detector.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(50, 50)
)

if len(faces) == 0:
    print("No face detected!")
    cv2.imshow("Prediction", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    exit()

# ==========================================
# Predict Age and Gender
# ==========================================

for (x, y, w, h) in faces:

    face = image[y:y+h, x:x+w]

    face = cv2.resize(face, (128, 128))

    face = face.astype(np.float32) / 255.0

    face = np.expand_dims(face, axis=0)

    age_pred, gender_pred = model.predict(face, verbose=0)

    # Version 1: Age is NOT normalized
    predicted_age = int(age_pred[0][0])

    predicted_gender = gender_labels[np.argmax(gender_pred)]

    print("Predicted Age :", predicted_age)
    print("Predicted Gender :", predicted_gender)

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

# ==========================================
# Show Result
# ==========================================

cv2.imshow("Age & Gender Detection", display)

cv2.waitKey(0)

cv2.destroyAllWindows()