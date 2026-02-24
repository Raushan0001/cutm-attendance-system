import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the uniform detection model
model = load_model('static\uniform_model_cnn_detection_model.h5')

# Load the video capture
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess the frame
    frame = cv2.resize(frame, (224, 224))
    frame = frame / 255.0

    # Detect the uniform
    prediction = model.predict(frame)

    # Check if the uniform is detected
    if prediction > 0.5:
        print("Uniform detected")
    else:
        print("Uniform not detected")

    # Draw a rectangle around the detected uniform
    if prediction > 0.5:
        x, y, w, h = 0, 0, frame.shape[1], frame.shape[0]
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Display the frame
    cv2.imshow('Frame', frame)

    # Exit on key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video capture and close all windows
cap.release()
cv2.destroyAllWindows()