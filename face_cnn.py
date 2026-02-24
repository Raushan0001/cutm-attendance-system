from keras.models import load_model
from keras.layers import Dense, Dropout
from keras.models import Sequential
import numpy as np
import cv2
import os
import joblib

# Load the pre-trained FaceNet model
facenet_model = load_model('facenet_model.h5')  # Ensure this path points to your FaceNet model

# Function to get the FaceNet embedding of an image
def get_embedding(model, face):
    # Resize the image to FaceNet input size
    face = cv2.resize(face, (160, 160))  # FaceNet expects 160x160 input
    face = face.astype('float32')
    
    # Normalize pixel values
    mean, std = face.mean(), face.std()
    face = (face - mean) / std
    
    # Add batch dimension
    face = np.expand_dims(face, axis=0)
    
    # Get the embedding
    embedding = model.predict(face)
    return embedding[0]  # Return the embedding as a 1D array

# Train the CNN model on FaceNet embeddings
def train_model():
    faces = []  # List to hold face embeddings
    labels = []  # List to hold corresponding labels
    userlist = os.listdir('static/faces')  # List of user folders
    
    # Loop through each user's folder and process images
    for user in userlist:
        user_folder = os.path.join('static/faces', user)
        for imgname in os.listdir(user_folder):
            img_path = os.path.join(user_folder, imgname)
            img = cv2.imread(img_path)
            if img is not None:
                # Get FaceNet embedding for the face
                embedding = get_embedding(facenet_model, img)
                faces.append(embedding)
                labels.append(user)
    
    # Convert lists to numpy arrays for training
    faces = np.array(faces)
    labels = np.array(labels)
    
    # Convert labels (usernames) into integers for CNN training
    label_mapping = {user: idx for idx, user in enumerate(userlist)}
    numeric_labels = np.array([label_mapping[user] for user in labels])

    # Build a CNN model for classification
    cnn = Sequential([
        Dense(128, activation='relu', input_shape=(faces.shape[1],)),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dense(len(userlist), activation='softmax')  # Output layer with 'n' users as classes
    ])
    
    # Compile the CNN model
    cnn.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    # Train the CNN model on FaceNet embeddings
    cnn.fit(faces, numeric_labels, epochs=50, batch_size=32, verbose=1)
    
    # Save the trained CNN model
    cnn.save('face_recognition_cnn_model.h5')
    
    # Optionally, save the label mapping so it can be used during prediction
    joblib.dump(label_mapping, 'label_mapping.pkl')

    # Update the global model reference to use the newly trained CNN model
    global model
    model = cnn

