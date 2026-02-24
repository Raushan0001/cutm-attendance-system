import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Define the dataset path
dataset_path = r'static\faces'

# Define the image size
image_size = (224, 224)

# Define the batch size
batch_size = 32

# Define the number of epochs
epochs = 10

# Load the dataset
X = []
y = []
labels = os.listdir(dataset_path)
label_dict = {label: i for i, label in enumerate(labels)}
for label in labels:
    for image in os.listdir(os.path.join(dataset_path, label)):
        img = cv2.imread(os.path.join(dataset_path, label, image))
        img = cv2.resize(img, image_size)
        X.append(img)
        y.append(label_dict[label])

# Convert the data to numpy arrays
X = np.array(X)
y = np.array(y)

# One-hot encode the labels
y = to_categorical(y, len(labels))

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalize the data
X_train = X_train / 255.0
X_test = X_test / 255.0

# Define the model architecture
model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(image_size[0], image_size[1], 3)))
model.add(MaxPooling2D((2, 2)))
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))
model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(len(labels), activation='softmax'))

# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, batch_size=batch_size, epochs=epochs, validation_data=(X_test, y_test))

# Save the model
model.save('face_detection_model.h5')