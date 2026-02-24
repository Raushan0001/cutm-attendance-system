import cv2
import os
import numpy as np
from PIL import Image

DATASET_PATH = "static/faces"
MODEL_XML_PATH = "trainer.yml"

def train_recognizer():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces = []
    ids = []
    label_map = {}  # name -> numeric ID
    current_id = 0

    for person_name in os.listdir(DATASET_PATH):
        person_path = os.path.join(DATASET_PATH, person_name)
        if not os.path.isdir(person_path):
            continue

        # Assign ID automatically
        if person_name not in label_map:
            label_map[person_name] = current_id
            current_id += 1
        person_id = label_map[person_name]

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            try:
                pil_img = Image.open(img_path).convert('L')  # grayscale
                img_np = np.array(pil_img, 'uint8')
                faces.append(img_np)
                ids.append(person_id)
            except:
                continue

    if len(faces) == 0:
        print("No images found in dataset!")
        return

    recognizer.train(faces, np.array(ids))
    recognizer.save(MODEL_XML_PATH)

    # Save label map for later use
    with open("labels.txt", "w") as f:
        for name, id_val in label_map.items():
            f.write(f"{id_val}:{name}\n")

    print("Training complete. Model saved as trainer.yml and labels.txt")

if __name__ == "__main__":
    train_recognizer()
