import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import tensorflow.keras.backend as K

# Step 1: Define the FaceNet model
def create_facenet_model(input_shape=(160, 160, 3)):
    # Input layers for anchor, positive, and negative images
    anchor_input = layers.Input(shape=input_shape, name="anchor_input")
    positive_input = layers.Input(shape=input_shape, name="positive_input")
    negative_input = layers.Input(shape=input_shape, name="negative_input")

    # Shared Convolutional Base (the same model for all three inputs)
    def conv_net(input):
        x = layers.Conv2D(64, (3, 3), padding='same')(input)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)

        x = layers.MaxPooling2D(pool_size=(2, 2))(x)

        x = layers.Conv2D(128, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)

        x = layers.MaxPooling2D(pool_size=(2, 2))(x)

        x = layers.Conv2D(256, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)

        x = layers.MaxPooling2D(pool_size=(2, 2))(x)

        # Flatten the output
        x = layers.Flatten()(x)

        # Fully Connected Layer for embedding
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dense(128)(x)  # Output Layer (128-dimensional embeddings)

        return x

    # Generate embeddings for anchor, positive, and negative
    anchor_embedding = conv_net(anchor_input)
    positive_embedding = conv_net(positive_input)
    negative_embedding = conv_net(negative_input)

    # Concatenate embeddings to handle them in a single tensor
    output = layers.Concatenate()([anchor_embedding, positive_embedding, negative_embedding])

    # Model with three inputs (anchor, positive, negative) and one output (concatenated embeddings)
    facenet_model = models.Model(inputs=[anchor_input, positive_input, negative_input], outputs=output)

    return facenet_model

# Step 2: Define the triplet loss function
def triplet_loss(y_true, y_pred, alpha=0.2):
    # Split the concatenated embeddings into anchor, positive, and negative
    anchor, positive, negative = tf.split(y_pred, num_or_size_splits=3, axis=1)

    pos_dist = K.sum(K.square(anchor - positive), axis=1)
    neg_dist = K.sum(K.square(anchor - negative), axis=1)
    basic_loss = pos_dist - neg_dist + alpha
    return K.mean(K.maximum(basic_loss, 0.0))

# Step 3: Load images from the folder
def load_images_from_folder(folder):
    images = []
    labels = []
    for label in os.listdir(folder):
        label_folder = os.path.join(folder, label)
        if os.path.isdir(label_folder):
            for filename in os.listdir(label_folder):
                img = load_img(os.path.join(label_folder, filename), target_size=(160, 160))
                img = img_to_array(img) / 255.0  # Normalize the image
                images.append(img)
                labels.append(label)
    return np.array(images), np.array(labels)

# Step 4: Generate triplets (for simplicity, this is a naive implementation)
def generate_triplets(dataset_path, batch_size=32):
    images, labels = load_images_from_folder(dataset_path)
    while True:
        anchor_indices = np.random.choice(len(images), batch_size)
        positive_indices = anchor_indices.copy()
        negative_indices = np.random.choice(len(images), batch_size)

        # Ensure positive and negative samples are different
        for i in range(batch_size):
            while labels[positive_indices[i]] == labels[negative_indices[i]]:
                negative_indices[i] = np.random.choice(len(images))

        anchors = images[anchor_indices]
        positives = images[positive_indices]
        negatives = images[negative_indices]

        # Yield a batch of triplets (anchors, positives, negatives)
        yield (anchors, positives, negatives), np.zeros((batch_size, 1))

# Step 5: Train the model
if __name__ == "__main__":
    dataset_path = r'static\faces'  # Change this to your dataset path
    facenet_model = create_facenet_model()
    facenet_model.compile(optimizer='adam', loss=triplet_loss)

    # Use tf.data.Dataset to create the dataset
    triplet_dataset = tf.data.Dataset.from_generator(
        lambda: generate_triplets(dataset_path),
        output_signature=(
            (
                tf.TensorSpec(shape=(None, 160, 160, 3), dtype=tf.float32),  # anchors
                tf.TensorSpec(shape=(None, 160, 160, 3), dtype=tf.float32),  # positives
                tf.TensorSpec(shape=(None, 160, 160, 3), dtype=tf.float32)   # negatives
            ),
            tf.TensorSpec(shape=(None, 1), dtype=tf.float32)  # labels (zeros)
        )
    )

    # Fit the model with the triplet dataset
    facenet_model.fit(triplet_dataset, steps_per_epoch=100, epochs=10)

    # Save the model
    facenet_model.save('models/facenet_keras.h5')
