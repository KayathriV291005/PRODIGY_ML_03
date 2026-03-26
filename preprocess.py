import os
import cv2
import numpy as np

IMG_SIZE = 64

def load_data(data_dir):
    data = []
    labels = []

    categories = ["cats", "dogs"]

    for category in categories:
        path = os.path.join(data_dir, category)

        if not os.path.exists(path):
            print(f"Folder not found: {path}")
            continue

        label = 0 if category == "cats" else 1

        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)

            try:
                img = cv2.imread(img_path)

                if img is None:
                    continue

                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img / 255.0

                data.append(img.flatten())
                labels.append(label)

            except:
                continue

    return np.array(data), np.array(labels)