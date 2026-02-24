import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

def train_and_save_model():
    uniform_images = []
    labels = []
    
    # Load uniform images
    uniform_list = os.listdir('static/uniforms01')
    for imgname in uniform_list:
        img = cv2.imread(os.path.join('static/uniforms01', imgname))
        if img is not None:
            uniform_images.append(cv2.resize(img, (240, 240)))  # Resize to 240x240
            labels.append(1)
    
    # Load non-uniform images
    no_uniform_images = []
    no_uniform_list = os.listdir('static/no_uniforms01')
    for imgname in no_uniform_list:
        img = cv2.imread(os.path.join('static/no_uniforms01', imgname))
        if img is not None:
            no_uniform_images.append(cv2.resize(img, (240, 240)))  # Resize to 240x240
            labels.append(0)

    uniform_images.extend(no_uniform_images)
    uniform_images = np.array(uniform_images)
    labels = np.array(labels)

    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(240, 240, 3)),  # Ensure input shape matches resized images
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(uniform_images, labels, epochs=50, validation_split=0.2)
    model.save('static/uniform_model_cnn_detection_model.h5')
 
if __name__ == "__main__":
    train_and_save_model()
