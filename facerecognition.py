import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the CNN model
face_model = load_model('face_detection_model.h5')

# Initialize the video capture
cap = cv2.VideoCapture(0)

while True:
    # Read a frame from the video stream
    ret, frame = cap.read()
    if not ret:
        break

    # Convert the frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the grayscale frame using the CNN model
    faces = []
    for i in range(0, frame.shape[0], 100):
        for j in range(0, frame.shape[1], 100):
            face_roi = frame[i:i+100, j:j+100]
            face_roi = cv2.resize(face_roi, (224, 224))
            face_roi = face_roi / 255.0
            prediction = face_model.predict(face_roi.reshape(1, 224, 224, 3))
            if prediction[0][0] > 0.5:
                faces.append((j, i, 100, 100))

    # Create a list to store the detected faces
    detected_faces = []

    # Iterate over the detected faces
    for (x, y, w, h) in faces:
        # Extract the face region from the original frame
        face = frame[y:y+h, x:x+w]

        # Resize the face to a uniform size (e.g., 100x100 pixels)
        resized_face = cv2.resize(face, (100, 100))

        # Add the resized face to the list of detected faces
        detected_faces.append(resized_face)

        # Draw a rectangle around the face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Display the original frame with faces
    cv2.imshow('Original Frame', frame)

    # Display the detected faces in a grid
    if len(detected_faces) > 0:
        num_faces = len(detected_faces)
        num_cols = 5
        num_rows = (num_faces + num_cols - 1) // num_cols
        face_grid = np.zeros((num_rows * 100, num_cols * 100, 3), dtype=np.uint8)

        for i, face in enumerate(detected_faces):
            row = i // num_cols
            col = i % num_cols
            face_grid[row*100:(row+1)*100, col*100:(col+1)*100] = face

        # Display the face grid
        cv2.imshow('Face Grid', face_grid)

    # Exit on key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video capture and close all windows
cap.release()
cv2.destroyAllWindows()